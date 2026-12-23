# Where the tables come from

`boards.npz` holds 14 public leaderboards as counts. For every board there are two arrays with the axes model, harness and task: `..._passes` (solved runs) and `..._runs` (all runs, 0 = never run).

What we changed: we kept only solved or not solved, counted the runs, and replaced all names by positions. The order of models, harnesses and tasks has no meaning.

| arrays | source | license |
|---|---|---|
| `harnesstax_60_tasks`, `harnesstax_terminal_bench_4`, `harnesstax_science` | [melissapan/harnesstax](https://huggingface.co/datasets/melissapan/harnesstax), paper [2612.05657](https://arxiv.org/abs/2612.05657) | CC BY 4.0 |
| `harness_buy_45_hard_tasks`, `harness_buy_447_tasks` | [YangzeLiu/what-does-a-harness-buy](https://github.com/YangzeLiu/what-does-a-harness-buy), paper [2610.04433](https://arxiv.org/abs/2610.04433) | CC BY 4.0 |
| `pairing` (also `example/one_run_per_task.csv`) | [lisazhao-gz/pairing-matters](https://github.com/lisazhao-gz/pairing-matters), paper [2610.32131](https://arxiv.org/abs/2610.32131) | CC BY 4.0 |
| `harbor_index`, `hal_...` (six boards of the Holistic Agent Leaderboard) | [hardy-education/scaffold_eval](https://github.com/hardy-education/scaffold_eval), paper [2610.00651](https://arxiv.org/abs/2610.00651) | MIT |
| `terminal_bench_2` | [dariakryvosheieva/agent-psychometrics](https://github.com/dariakryvosheieva/agent-psychometrics), paper [2604.00594](https://arxiv.org/abs/2604.00594) | MIT |

All were read on December 22, 2026.

**Not here:** FrontierHarness v1.1 states no license, and Right Fit is CC BY-NC 4.0. For these two boards we publish only our own derived numbers, in `results/`. The four lists with repeated runs aren't copied here either. They are public: [SWE-rebench trajectories](https://huggingface.co/datasets/nebius/SWE-rebench-leaderboard-trajectories) (CC BY 4.0), [Terminal-Bench trajectories](https://huggingface.co/datasets/yoonholee/terminalbench-trajectories) (Apache 2.0) and the ArXivMath outputs of [MathArena](https://huggingface.co/MathArena) (CC BY-SA 4.0).

`example/disputed_tasks_run_again.csv` is made up by hand.

## MIT License for `harbor_index`, `hal_...` and `terminal_bench_2`

Copyright (c) 2026 The Authors (hardy-education/scaffold_eval)
Copyright (c) 2026 Fulcrum (dariakryvosheieva/agent-psychometrics)

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
