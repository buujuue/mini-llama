cmake_minimum_required(VERSION 3.16)

project(mini_llama LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(Threads REQUIRED)
add_library(mini_llama STATIC
    src/thread_pool.cpp
    src/tensor.cpp
    src/quant.cpp
    src/backend.cpp
    src/ops.cpp
    src/matmul_optimized.cpp
    src/batch.cpp
    src/kv_cache.cpp
    src/forward.cpp
    src/sampler.cpp
    src/debug.cpp
    src/chat.cpp
    src/prompt_builder.cpp
    src/terminal.cpp
    src/loader.cpp
    src/radix_tree.cpp
    src/request_context.cpp
    src/gguf.cpp
    src/gguf_loader.cpp
    src/tokenizer/ascii_tokenizer.cpp
    src/tokenizer/json_vocab_tokenizer.cpp
    src/tokenizer/bpe_tokenizer.cpp
    src/tokenizer/gguf_tokenizer.cpp
)

target_link_libraries(mini_llama PUBLIC Threads::Threads)
target_include_directories(mini_llama PUBLIC
    "${PROJECT_SOURCE_DIR}/include"
)

if(MSVC)
    target_compile_options(mini_llama PUBLIC /utf-8)
endif()

add_executable(mini-llama src/main.cpp)
target_link_libraries(mini-llama PRIVATE mini_llama)

# Windows 下把编译器配套运行库复制到命令行程序目录，避免 PATH 中旧版本 DLL 冲突。
if(MINGW)
    get_filename_component(mini_llama_mingw_bin "${CMAKE_CXX_COMPILER}" DIRECTORY)
    foreach(runtime IN ITEMS libstdc++-6.dll libwinpthread-1.dll
                             libgcc_s_seh-1.dll libgcc_s_sjlj-1.dll libgcc_s_dw2-1.dll)
        if(EXISTS "${mini_llama_mingw_bin}/${runtime}")
            add_custom_command(TARGET mini-llama POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    "${mini_llama_mingw_bin}/${runtime}"
                    "$<TARGET_FILE_DIR:mini-llama>/${runtime}"
            )
        endif()
    endforeach()
endif()

include(CTest)
if(BUILD_TESTING)
    find_package(Python3 COMPONENTS Interpreter REQUIRED)
    add_test(
        NAME golden-logits
        COMMAND ${CMAKE_COMMAND} -E env
            MINI_LLAMA_BIN=$<TARGET_FILE:mini-llama>
            ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/scripts/test_golden.py
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    )
    add_subdirectory(test)
endif()
