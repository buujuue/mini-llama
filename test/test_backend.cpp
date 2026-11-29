#include <gtest/gtest.h>

#include <stdexcept>
#include <string>

#include "backend.h"

TEST(BackendTest, ParsesSupportedNames) {
    BackendKind kind = BackendKind::Cuda;
    EXPECT_TRUE(ParseBackendKind("cpu", kind));
    EXPECT_EQ(kind, BackendKind::Cpu);
    EXPECT_TRUE(ParseBackendKind("cuda", kind));
    EXPECT_EQ(kind, BackendKind::Cuda);
}

TEST(BackendTest, RejectsUnsupportedNamesWithoutChangingKind) {
    BackendKind kind = BackendKind::Cuda;
    EXPECT_FALSE(ParseBackendKind("", kind));
    EXPECT_EQ(kind, BackendKind::Cuda);
    EXPECT_FALSE(ParseBackendKind("CPU", kind));
    EXPECT_EQ(kind, BackendKind::Cuda);
    EXPECT_FALSE(ParseBackendKind("gpu", kind));
    EXPECT_EQ(kind, BackendKind::Cuda);
}

TEST(BackendTest, NamesBackendKinds) {
    EXPECT_EQ(BackendKindName(BackendKind::Cpu), "cpu");
    EXPECT_EQ(BackendKindName(BackendKind::Cuda), "cuda");
}

TEST(BackendTest, AcceptsCpuConfigWithoutDevice) {
    BackendConfig config;
    EXPECT_NO_THROW(ValidateBackend(config));

    config.device_id = 7;
    EXPECT_NO_THROW(ValidateBackend(config));
}

TEST(BackendTest, RejectsDeviceWithCpuBackend) {
    BackendConfig config;
    config.device_id = 0;
    config.device_id_set = true;
    EXPECT_THROW(ValidateBackend(config), std::runtime_error);
}

TEST(BackendTest, RejectsCudaBackend) {
    BackendConfig config;
    config.kind = BackendKind::Cuda;
    EXPECT_THROW(ValidateBackend(config), std::logic_error);
}

TEST(BackendTest, DescribesCpuExecution) {
    BackendConfig config;
    EXPECT_EQ(BackendExecutionNote(config), "compute: cpu");
}

TEST(BackendTest, CudaExecutionNoteThrows) {
    BackendConfig config;
    config.kind = BackendKind::Cuda;
    EXPECT_THROW(BackendExecutionNote(config), std::logic_error);
}

TEST(BackendTest, CudaQueriesThrow) {
    EXPECT_THROW(CudaBackendBuilt(), std::logic_error);
    EXPECT_THROW(CudaBackendAvailable(), std::logic_error);
    EXPECT_THROW(CudaBackendAvailable(1), std::logic_error);
    EXPECT_THROW(CudaDeviceSummary(), std::logic_error);
    EXPECT_THROW(CudaDeviceSummary(1), std::logic_error);
}
