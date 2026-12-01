# Environments

Two environments, deliberately pinned to the **same torch version**.

| | where | torch | python | why |
|---|---|---|---|---|
| evaluation | `docker/Dockerfile` | 2.4.0+cpu | 3.8 | Ubuntu 20.04 is what PyRep/CoppeliaSim 4.1 need; Python 3.8 caps torch at 2.4.x |
| training | `requirements-train.txt` | 2.4.0+cu121 | 3.10 | CentOS 7 (glibc 2.17) needs manylinux2014 wheels, which 2.4.0 still ships |

The shared `torch==2.4.0` pin is the important part: a checkpoint trained on the
cluster is loaded in the evaluation container, and matching torch versions
removes a class of failure that would only surface on evaluation day.

**Save checkpoints as `state_dict`, not pickled module objects.** The Python
versions differ (3.10 vs 3.8), and a `state_dict` crosses that boundary while a
pickled `nn.Module` may not. This is the same coupling that makes the authors'
released `model.pt` execute code when loaded.

## Verifying a checkpoint will load before you rely on it

```sh
# in the container, after training
./docker/run.sh python3 -c "
import torch; sd = torch.load('checkpoints/<run>/model.pt', map_location='cpu')
print(type(sd), len(sd) if hasattr(sd,'__len__') else '')"
```

Do this after the *first* checkpoint is written, not after the last.
