from multiprocessing import cpu_count, Pool
num_workers = min(max(cpu_count() - 1, 1), 10)
with Pool(processes=num_workers) as pool:
    results = pool.starmap()