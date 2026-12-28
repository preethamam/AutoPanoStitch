"""Many image sets at the same time."""

from __future__ import annotations

import atexit
import multiprocessing
from collections.abc import Sequence
from concurrent.futures import Future, ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from typing import Any, ClassVar, TextIO

from autopanostitch.gpu.device_pool import DevicePool
from autopanostitch.images.image_set import ImageSet
from autopanostitch.settings.settings import Settings
from autopanostitch.utils.kernel_loader import KernelLoader
from autopanostitch.utils.kernels import Runtime
from autopanostitch.utils.message_log import MessageLog
from autopanostitch.utils.process_exit import ProcessExit
from autopanostitch.utils.system_memory import SystemMemory

from .stitcher import Stitcher
from .warm_up import WarmUp


class SetWorker:
    """Runs in a process of its own and stitches one image set after the other."""

    _stitcher: ClassVar[Stitcher | None] = None

    @classmethod
    def start(cls, settings: Settings, turn: Any, users: int) -> None:
        """Prepare the process; every process prefers another GPU.

        Args:
            settings: Settings of the program.
            turn: Shared counter of the processes that have started.
            users: Number of processes that share each GPU.
        """
        atexit.register(ProcessExit.leave)
        with turn.get_lock():
            first = turn.value
            turn.value += 1
        devices = DevicePool(settings.parallel.max_gpus, first, users)
        cls._stitcher = Stitcher(settings, devices=devices)

    @classmethod
    def stitch(cls, folder: Path, number: int, threads: int) -> tuple[bool, str]:
        """Stitch an image set.

        Args:
            folder: Folder of the images.
            number: Number of the image set.
            threads: Largest number of threads.

        Returns:
            Whether it worked, and the messages.
        """
        assert cls._stitcher is not None
        log = MessageLog()
        with Runtime.limited(threads):
            is_done = cls._stitcher.try_run(folder, number, log)
        return is_done, log.text


class SetRunner:
    """Stitches many image sets and saves the panoramas.

    Several processes do this at the same time, the sets with the most images first.
    """

    #: Some steps of large sets use only one thread, so they get this multiple of their share.
    LARGE_SET_THREADS = 4
    GIGABYTES_PER_SET = 5

    def __init__(self, stitcher: Stitcher) -> None:
        """Initialize the runner.

        Args:
            stitcher: Stitcher for sets that run in this process; the other processes use its
                settings.
        """
        self._stitcher = stitcher
        self._settings = stitcher.settings

    def run(self, folders: Sequence[Path], numbers: Sequence[int] | None = None) -> list[int]:
        """Stitch some image sets.

        Args:
            folders: Folders of all image sets.
            numbers: Numbers of the sets to stitch, which count from 1; None: all.

        Returns:
            Numbers of the sets that failed.
        """
        selected = list(range(1, len(folders) + 1)) if numbers is None else list(numbers)
        with Runtime.limited(self._settings.parallel.num_workers):
            file = self._open_log()
            if file is None:
                return self._run(folders, selected, MessageLog(self._stitcher.sink))

            def write(text: str) -> None:
                self._stitcher.sink(text)
                file.write(text)
                file.flush()

            with file:
                return self._run(folders, selected, MessageLog(write))

    def _open_log(self) -> TextIO | None:
        """Open the log file.

        Returns:
            Empty file, or None if the settings ask for no log.
        """
        files = self._settings.files
        folder = files.log_folder or files.save_folder
        if not files.write_log or not folder:
            return None
        Path(folder).mkdir(parents=True, exist_ok=True)
        return (Path(folder) / "log.txt").open("w", encoding="utf-8")

    def _run(self, folders: Sequence[Path], selected: list[int], log: MessageLog) -> list[int]:
        """Stitch the selected sets in several processes, or in this one.

        Args:
            folders: Folders of all image sets.
            selected: Numbers of the sets to stitch.
            log: Receives the messages.

        Returns:
            Numbers of the sets that failed.
        """
        WarmUp(self._settings).run_once(self._stitcher.devices, log)
        counts = {number: len(ImageSet.image_files(folders[number - 1])) for number in selected}
        largest = self._settings.parallel.large_set
        at_once = self._sets_at_once(log) if len(selected) > 1 else 1
        if at_once == 1:
            return self._run_alone(folders, selected, log)

        users = -(-at_once // max(len(self._stitcher.devices), 1))
        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(
            at_once,
            mp_context=context,
            initializer=SetWorker.start,
            initargs=(self._settings, context.Value("i", 0), users),
        ) as processes:
            failed, missing = [], []
            jobs: dict[Future[tuple[bool, str]], int] = {}
            for number in sorted(selected, key=lambda n: -counts[n]):
                threads = max(1, Runtime.threads() // at_once)
                if counts[number] > largest:
                    threads = min(self.LARGE_SET_THREADS * threads, Runtime.threads())
                job = processes.submit(SetWorker.stitch, folders[number - 1], number, threads)
                jobs[job] = number
            for job in as_completed(jobs):
                try:
                    is_done, text = job.result()
                except BrokenProcessPool:
                    missing.append(jobs[job])
                    continue
                log.write(text)
                if not is_done:
                    failed.append(jobs[job])
        # A process can end, for example if the memory is full; then these sets are left
        if missing:
            log.warn("a process ended unexpectedly; its image sets are repeated one by one.")
        return sorted(failed + self._run_alone(folders, sorted(missing), log))

    def _run_alone(
        self,
        folders: Sequence[Path],
        numbers: Sequence[int],
        log: MessageLog,
    ) -> list[int]:
        """Stitch sets one after the other in this process.

        Args:
            folders: Folders of all image sets.
            numbers: Numbers of the sets to stitch.
            log: Receives the messages.

        Returns:
            Numbers of the sets that failed.
        """
        failed = []
        for number in numbers:
            folder = folders[number - 1]
            if not self._stitcher.try_run(folder, number, log):
                failed.append(number)
        KernelLoader.save()
        return failed

    def _sets_at_once(self, log: MessageLog) -> int:
        """Choose how many sets are stitched at the same time.

        Args:
            log: Receives a message if the free memory limits the number.

        Returns:
            Number of processes.
        """
        setting = self._settings.parallel.image_sets
        if setting != "auto":
            return int(setting)
        wanted = min(2 * max(1, len(self._stitcher.devices)), Runtime.threads())
        free = SystemMemory.free_gigabytes()
        fitting = max(1, int(free / self.GIGABYTES_PER_SET))
        if free <= 0 or fitting >= wanted:
            return wanted
        log.add(
            f"{free:.0f} GB of memory are free: stitching {fitting} image set(s) at the same "
            f"time instead of {wanted}."
        )
        return fitting
