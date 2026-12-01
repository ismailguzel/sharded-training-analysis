# Communication in sharded language model training

Analysis code for *Communication volume, overlap, and iteration time in sharded language model training*.

Run the script with Python 3.10 or later and the study's Supporting Data S1 archive. It reads the ZIP directly and uses only the Python standard library.

```shell
python3 analyze.py /path/to/Supporting-Data-S1.zip
```

The first table summarizes each configuration at each GPU count using the three unprofiled launch means and a separate profile. The script averages the overlap fractions across ranks and divides each timeline duration by the ten captured iterations. It reconstructs bus-equivalent volume from collective counts, using the actual communicator size and retaining operation classes with at least one decimal GB of logged payload across the job. Per-rank, per-iteration volume uses all 80 iterations.

The remaining output gives the ZeRO-3 overlap-setting timing contrasts and the pooled descriptive fits for three volume definitions. The comparison uses independent launches grouped by setting. The README inside Supporting Data S1 describes the input fields.
