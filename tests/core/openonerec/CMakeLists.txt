include(cc_test)

cc_test(
  NAME
    openonerec_kv_bridge_test
  SRCS
    openonerec_kv_bridge_test.cpp
  DEPS
    :distributed_runtime
    :request
    GTest::gtest_main
)
