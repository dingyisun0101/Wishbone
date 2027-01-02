# Initial campaign on 3584410

The [initial report](report/README.md) covers all 2,940 timed processes and 172 diagnostics. Its [plan](plan.json) set a 1.10 ceiling for the upper endpoint of each large-workload time ratio. Seventeen passed and four were inconclusive. No workload had a lower endpoint above 1.10. The median alone cannot qualify a workload.

| Workload | Median ratio | 95% interval | Automatic step time in blocks 1 through 4, µs |
| --- | ---: | ---: | --- |
| Batched matrix-vector product | 1.051 | [1.009, 1.125] | 33.49, 35.08, 35.05, 35.27 |
| Dot product | 0.912 | [0.837, 1.466] | 19.35, 19.66, 19.14, 34.15 |
| Field update | 0.808 | [0.714, 1.247] | 10.62, 11.87, 10.74, 22.63 |
| Sparse update | 0.703 | [0.589, 1.225] | 8.18, 8.09, 8.14, 21.28 |

The last column gives each process's median recurring time. Three workloads slowed together in the final block. The batched product was close to the limit throughout. The fastest pinned cuBLAS reference ranged from 31.11 to 33.30 µs per step.

Other builds were active when the campaign ended. Host activity during individual samples was not recorded, so the cause of the shifts remains uncertain. The four blocks are preserved in full. The [report procedure](../../../../benches/README.md#read-and-reproduce-the-report) reproduces this result from the compressed samples.
