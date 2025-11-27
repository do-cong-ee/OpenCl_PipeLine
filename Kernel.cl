__kernel void integral(
 __global double * g_sum,
 __local double * l_sum,
 int TotalNum,
 double dx
)
// 실수 1 write 하는 부분에는 const 쓰면안됨..
// 실수 2 Total num 은 그냥선언? 
{
	
    int gid = get_global_id(0);
	//전체 NDRange 에서 work item 의 0차원 위치.
	int lid = get_local_id(0);
	//work group 내의 work item 의 상대적 위치 
	int group_id = get_group_id(0);
	//현재 work item 이 속한 work group 의 0차원 위치
	int local_size = get_local_size(0);
	// work group 에 있는 work item 의 수 

	double x = (double)gid / (double)TotalNum; //x 값의 위치
	double fx = (3.0 * x * x + 2.0 * x + 1.0) * dx; //y값의 위치

	if (gid < TotalNum) {
    l_sum[lid] = fx;
	} else {
    l_sum[lid] = 0.0;
	}
	barrier(CLK_LOCAL_MEM_FENCE);

	for (int stride = local_size / 2; stride > 0; stride >>= 1) {
		if (lid < stride) {
			l_sum[lid] += l_sum[lid + stride];
		}
		barrier(CLK_LOCAL_MEM_FENCE);
	}

	if (lid == 0) {
		g_sum[group_id] = l_sum[0];
	}
}