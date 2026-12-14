## Reference run

Windows 11 x64, i7-12700H, 16 GB, CPU, Python 3.12.16, Torch 2.7.1+cpu, seed 42. Process high-water RAM includes earlier trials. No GPU benchmark. Single run, timing includes cold starts.

| Method | samples_s | Train s | Peak MB |
|---|---:|---:|---:|
| single | 116232.35688 | 0.037 | 297.8 |
| explicit | 43680.42267 | 0.099 | 299.9 |
| bucket | 88541.19607 | 0.049 | 299.7 |
| accumulate | 48053.87921 | 0.090 | 299.6 |
| ddp | 81518.50192 | 0.053 | 299.9 |
