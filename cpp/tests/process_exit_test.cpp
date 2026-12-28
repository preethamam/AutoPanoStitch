#include "autopanostitch/process_exit.h"

#include <gtest/gtest.h>

namespace autopanostitch {
namespace {

TEST(ProcessExitDeathTest, KeepsTheExitCode) {
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  EXPECT_EXIT(ProcessExit::leave(0), ::testing::ExitedWithCode(0), "");
  EXPECT_EXIT(ProcessExit::leave(3), ::testing::ExitedWithCode(3), "");
}

}  // namespace
}  // namespace autopanostitch
