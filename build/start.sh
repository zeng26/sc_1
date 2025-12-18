./baseline
./new_baseline
#./openmp_baseline
#./openmp_final
 OMP_PROC_BIND=true OMP_PLACES=cores ./openmp_final
./thread_baseline
./thread_pool_baseline
#./numa_thread_pool
# g++ -O3 baseline.cpp -o baseline  && ./baseline
# g++ -O3 new_baseline.cpp -o new_baseline  && ./new_baseline

#g++ -O3 thread_baseline.cpp -o thread_baseline  && ./thread_baseline
#g++ -O3 thread_pool_baseline.cpp -o thread_pool_baseline  && ./thread_pool_baseline