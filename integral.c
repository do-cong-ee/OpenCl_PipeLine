#define _CRT_SECURE_NO_WARNINGS
#include "integral.h"
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

char* get_source_code(const char* file_name, size_t* len) {
    FILE* file = fopen(file_name, "rb");
    if (file == NULL) {
        printf("[%s:%d] Failed to open %s\n", __FILE__, __LINE__, file_name);
        exit(EXIT_FAILURE);
    }

    fseek(file, 0, SEEK_END);
    size_t length = (size_t)ftell(file);
    rewind(file);

    char* source_code = (char*)malloc(length + 1);
    fread(source_code, length, 1, file);
    source_code[length] = '\0';
    fclose(file);
    *len = length;

    return source_code;
}

void build_error(cl_program program, cl_device_id device, cl_int err) {
    if (err == CL_BUILD_PROGRAM_FAILURE) {
        size_t log_size;
        char* log;

        err = clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, 0, NULL, &log_size);
        CHECK_ERROR(err);

        log = (char*)malloc(log_size + 1);
        err = clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, log_size, log, NULL);
        CHECK_ERROR(err);

        log[log_size] = '\0';
        printf("Compiler error:\n%s\n", log);
        free(log);
        exit(0);
    };
}

double f(double x) {
    return (3 * x * x + 2 * x + 1);
}

double integral_seq(const int N) {
    double dx = 1.0 / (double)N;
    double sum = 0.0f;

    clock_t start = clock();
    for (int i = 0; i < N; i++)
        sum += f(i * dx) * dx;
    printf("Integral_seq\tExecution time: %lfsec\n", (float)(clock() - start) / CLOCKS_PER_SEC);

    return sum;
}

double integral_opencl(const int N) {
    /*
     * 플랫폼 탐색부터 커널 생성까지의 코드를 작성해주세요.
     */
    cl_int ciErrNum;

    // 플랫폼, 디바이스 탐색
    cl_platform_id platform;
    ciErrNum = clGetPlatformIDs(1, &platform, NULL); CHECK_ERROR(ciErrNum); // 첫번째 플랫폼

    cl_device_id device;
    ciErrNum = clGetDeviceIDs(platform, CL_DEVICE_TYPE_ALL, 1, &device, NULL); CHECK_ERROR(ciErrNum); // 첫번째 디바이스

    // 컨텍스트 생성
    cl_context_properties cps[3] = { CL_CONTEXT_PLATFORM, (cl_context_properties)platform, 0 };
    cl_context ctx = clCreateContext(cps, 1, &device, NULL, NULL, &ciErrNum); CHECK_ERROR(ciErrNum);

    // 커맨드 큐 생성 (in-order)
    cl_command_queue myqueue = clCreateCommandQueueWithProperties(ctx, device, 0, &ciErrNum); CHECK_ERROR(ciErrNum);

    // 커널 소스 로드 및 프로그램/커널 생성
    size_t kernel_source_size;
    char* kernel_source = get_source_code("kernel.cl", &kernel_source_size);
    cl_program program = clCreateProgramWithSource(ctx, 1, (const char**)&kernel_source, &kernel_source_size, &ciErrNum);
    CHECK_ERROR(ciErrNum);

    ciErrNum = clBuildProgram(program, 1, &device, "", NULL, NULL);
    build_error(program, device, ciErrNum); CHECK_ERROR(ciErrNum);

    cl_kernel mykernel = clCreateKernel(program, "integral", &ciErrNum); CHECK_ERROR(ciErrNum);

    /*
     * 여기서부터 병렬 처리를 위한 나머지 호스트 코드를 작성하세요.
     */

     // 디바이스 특성 확인: 최대 워크그룹 크기와 로컬 메모리 크기?? 을 해야 오류가 안남?
    size_t max_wg_size = 0;
    cl_ulong local_mem_size = 0;
    clGetDeviceInfo(device, CL_DEVICE_MAX_WORK_GROUP_SIZE, sizeof(size_t), &max_wg_size, NULL);
    clGetDeviceInfo(device, CL_DEVICE_LOCAL_MEM_SIZE, sizeof(cl_ulong), &local_mem_size, NULL);

    // 안전한 localws 선택 (double 사용, 로컬 메모리 제한 고려)
    size_t localws[1] = { 256 };
    if (localws[0] > max_wg_size) localws[0] = max_wg_size;
    while (localws[0] > 1 && (localws[0] * sizeof(double) > local_mem_size)) {
        localws[0] >>= 1; // 절반으로 줄이며 맞춤
    }
    if (localws[0] == 0) localws[0] = 1; // 안전장치

	// ?전체 워크아이템 수
    size_t globalws[1] = { ((size_t)N + localws[0] - 1) / localws[0] * localws[0] };

	//    부분의 합 개수 = 워크그룹 수 
    size_t num_groups = globalws[0] / localws[0];

    // 적분 간격
    double dx = 1.0 / (double)N;

    // 결과 수신 배열 및 출력 버퍼
    double* result = (double*)malloc(sizeof(double) * num_groups);
    cl_mem buffer_output = clCreateBuffer(ctx, CL_MEM_WRITE_ONLY, sizeof(double) * num_groups, NULL, &ciErrNum);
    CHECK_ERROR(ciErrNum);

    // 커널 인자 설정
    ciErrNum = clSetKernelArg(mykernel, 0, sizeof(cl_mem), (void*)&buffer_output);
    ciErrNum |= clSetKernelArg(mykernel, 1, sizeof(double) * localws[0], (void*)NULL); 
    ciErrNum |= clSetKernelArg(mykernel, 2, sizeof(int), (void*)&N);
    ciErrNum |= clSetKernelArg(mykernel, 3, sizeof(double), (void*)&dx);
    CHECK_ERROR(ciErrNum);

    // 커널 실행
    ciErrNum = clEnqueueNDRangeKernel(myqueue, mykernel, 1, NULL, globalws, localws, 0, NULL, NULL); CHECK_ERROR(ciErrNum);

    /*
     * 여기서부터 병렬 처리를 위한 나머지 호스트 코드를 작성하세요.
     */

     // 결과 읽기
    clock_t start = clock();
    ciErrNum = clEnqueueReadBuffer(myqueue, buffer_output, CL_TRUE, 0, sizeof(double) * num_groups, result, 0, NULL, NULL);
    CHECK_ERROR(ciErrNum);

    // 최종 합산
    double total = 0.0;
    for (size_t i = 0; i < num_groups; i++) {
        total += result[i];
    }

    printf("Integral_opencl\tTotal Execution time: %lfsec\n", (double)(clock() - start) / CLOCKS_PER_SEC);

    // 자원 해제
    clReleaseMemObject(buffer_output);
    clReleaseKernel(mykernel);
    clReleaseProgram(program);
#if defined(CL_VERSION_2_0)
    clReleaseCommandQueue(myqueue);
#else
    clReleaseCommandQueue(myqueue);
#endif
    clReleaseContext(ctx);
    free(kernel_source);
    free(result);

    return total;
}


double integral_opencl_overlap(const int N) {
    cl_int err;


    cl_platform_id platform;
    err = clGetPlatformIDs(1, &platform, NULL);
    CHECK_ERROR(err);

    cl_device_id device;
    err = clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, &device, NULL);
    CHECK_ERROR(err);

    cl_context context = clCreateContext(NULL, 1, &device, NULL, NULL, &err);
    CHECK_ERROR(err);

    // Overlap out-of-order command queue 생성
    cl_command_queue_properties props[] = { CL_QUEUE_PROPERTIES, CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE, 0 };
    cl_command_queue queue = clCreateCommandQueueWithProperties(context, device, props, &err);
    CHECK_ERROR(err);
    //cl_command_queue myqueue = clCreateCommandQueueWithProperties(ctx, device, 0, &ciErrNum); CHECK_ERROR(ciErrNum);
    // 커널 가져오기 
    size_t kernel_source_size;
    char* kernel_source = get_source_code("kernel.cl", &kernel_source_size);
    cl_program program = clCreateProgramWithSource(context, 1, (const char**)&kernel_source, &kernel_source_size, &err);
    CHECK_ERROR(err);

    err = clBuildProgram(program, 1, &device, "", NULL, NULL);
    build_error(program, device, err);
    CHECK_ERROR(err);

    cl_kernel kernel = clCreateKernel(program, "integral", &err);
    CHECK_ERROR(err);

    size_t max_wg_size;
    clGetDeviceInfo(device, CL_DEVICE_MAX_WORK_GROUP_SIZE,
        sizeof(size_t), &max_wg_size, NULL);
    size_t local_size = (max_wg_size < 256) ? max_wg_size : 256;
    int num_groups = (N + local_size - 1) / local_size;

    double dx = 1.0 / (double)N;
    double* psum = (double*)malloc(sizeof(double) * num_groups);

    cl_mem buf_psum = clCreateBuffer(context, CL_MEM_WRITE_ONLY, sizeof(double) * num_groups, NULL, &err);
    CHECK_ERROR(err);

    // 인자 설정 
    err = clSetKernelArg(kernel, 0, sizeof(cl_mem), &buf_psum);
    err |= clSetKernelArg(kernel, 1, sizeof(double) * local_size, NULL); // local memory
    err |= clSetKernelArg(kernel, 2, sizeof(int), &N);
    err |= clSetKernelArg(kernel, 3, sizeof(double), &dx);
    CHECK_ERROR(err);

    size_t global_size = num_groups * local_size;

    // ====== 통신-계산 중첩 실행 ======
    clock_t wall_start = clock();

    cl_event kernel_event, read_event;

    // 커널 실행
    err = clEnqueueNDRangeKernel(queue, kernel, 1, NULL, &global_size, &local_size, 0, NULL, &kernel_event);
    CHECK_ERROR(err);

    // 결과 읽기 (커널 이벤트와 overlap)
    err = clEnqueueReadBuffer(queue, buf_psum, CL_FALSE, 0, sizeof(double) * num_groups, psum, 1, &kernel_event, &read_event);
    CHECK_ERROR(err);

    // 모든 이벤트 완료 대기 cpu 에서 기다리는거임 ㅇㅇ 
    clWaitForEvents(1, &read_event);

    // 합치기 
    double sum = 0.0;
    for (int i = 0; i < num_groups; i++) {
        sum += psum[i];
    }

    double wall_sec = (double)(clock() - wall_start) / CLOCKS_PER_SEC;
    printf("Integral_opencl_overlap\tExecution time: %lf sec\n", wall_sec);

    // ====== 자원 해제 ======
    clReleaseEvent(kernel_event);
    clReleaseEvent(read_event);
    clReleaseMemObject(buf_psum);
    clReleaseKernel(kernel);
    clReleaseProgram(program);
    clReleaseCommandQueue(queue);
    clReleaseContext(context);
    free(kernel_source);
    free(psum);

    return sum;

}
/*
test commit eengi
*/