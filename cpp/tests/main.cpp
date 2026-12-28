#include <gtest/gtest.h>

#include "autopanostitch/process_exit.h"

int main(int argc, char** argv) {
  autopanostitch::ProcessExit::handle_interrupts();
  ::testing::InitGoogleTest(&argc, argv);
  autopanostitch::ProcessExit::leave(RUN_ALL_TESTS());
}
