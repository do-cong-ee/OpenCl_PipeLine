#include "integral.h"
#include <stdio.h>
#include <math.h>

void compare_result(double ans1, double ans2, double ans3) {
    double diff1 = fabs(ans1 - ans2);
    double diff2 = fabs(ans2 - ans3);
    double diff3 = fabs(ans3 - ans1);

    double err = 0.001;

    if (diff1 < err && diff2 < err && diff3 < err) {
        printf("\nAll versions match!\n");
    }
    else {
        printf("\nMismatch found!\n");
        if (diff1 >= err) printf("seq vs opencl mismatch\n");
        if (diff2 >= err) printf("opencl vs opencl-overlap mismatch\n");
        if (diff3 >= err) printf("opencl-overlap vs seq mismatch\n");
    }
}

int main() {
    double ans_seq, ans_opencl, ans_overlap;
    int N = 536870912;

    printf("Sequential version...\n");
    ans_seq = integral_seq(N);

    printf("\nOpenCL version...\n");
    ans_opencl = integral_opencl(N);

    printf("\nOpenCL communication-overlap version...\n");
    ans_overlap = integral_opencl_overlap(N);

    compare_result(ans_seq, ans_opencl, ans_overlap);
    return 0;
}