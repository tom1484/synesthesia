"""One entry point per pipeline stage: `python -m dml.stages.<stage> [exp=<ID>] [key=value ...]`.

| Stage | Isaac Gym | Environment |
| --- | --- | --- |
| collect | yes | simulator image (Python 3.8) |
| split | no | either |
| extract | no (GPU) | feature extraction, `python-feat` (Python 3.11) |
| train_encoder | no (GPU) | simulator image |
| probe, train_policy, dagger, evaluate | not written yet | |
"""
