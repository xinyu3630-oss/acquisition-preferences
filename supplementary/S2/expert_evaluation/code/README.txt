专家基线评估代码

文件
- evaluate_expert_baselines.py：评估脚本。
- protocol.json：已核对的五组场景、环境配置、依赖版本和源文件校验值。必须与脚本放在同一目录。
- run_evaluation.sh：本机启动入口，使用原实验 Python 环境。

本机正式运行（450回合，不训练模型）：
bash '/home/nono/.codex/.chatgpt-projects/g-p-6aeaec442a9081918c26919b6d62df70/outputs/expert_baseline_code_20261204/run_evaluation.sh'

仅核对输入与环境，不进行回合评估：
bash '/home/nono/.codex/.chatgpt-projects/g-p-6aeaec442a9081918c26919b6d62df70/outputs/expert_baseline_code_20261204/run_evaluation.sh' --check-only

试运行（每组1回合，共5回合，输出明确标为smoke_test，不能用作论文完整结果）：
bash '/home/nono/.codex/.chatgpt-projects/g-p-6aeaec442a9081918c26919b6d62df70/outputs/expert_baseline_code_20261204/run_evaluation.sh' --smoke-test

可选输出位置：在上面的命令后加 --out '/绝对路径/一个尚不存在的目录'。
默认结果写入脚本目录下results/，每次创建带UTC时间戳的新目录，不覆盖旧结果。

输入与依赖
本脚本使用现有实验源码和XML模型，不是脱离原项目独立运行的模拟器。
本机自动定位已核对的实验副本；其他机器用 --experiment-root 指定包含src/、assets/、results/的experiment目录。
Python 3.12.14、NumPy 2.3.5、MuJoCo 3.13.0与原记录保持一致。可用EXPERT_PYTHON环境变量指定Python解释器。
脚本启动前核对14个关键源文件、五组配置与逐回合记录中的场景编号、环境参数及运行版本；不一致时停止并说明原因，不自动更改原实验。

五组场景
Reacher E14：900000–900099（100）
Reacher E16/E17：1600000000–1600000099（100，共用）
Reacher E18：1800000000–1800000099（100）
PointNav：20000–20049（50）
PointMass：80000–80099（100）

输出
expert_episodes.csv：逐场景种子、成功/碰撞/超时、控制步数和终点距离。
expert_summary.csv及.json：每组场景数、成功次数、成功率、百分比成功率、平均回合步数等。
manifest.json：完成/失败状态、运行模式、依赖版本、代码与输入/输出校验值。
protocol.json：本次方案副本。

统计口径
success_rate为0–1比例，success_percent为0–100百分比。
mean_episode_steps对全部场景平均，包括失败与超时；不是仅成功回合的均值，也不是物理仿真子步数。
Reacher未定义碰撞指标，collision及n_collision为空/null，不能当成测得的零碰撞。
固定脚本专家每个场景运行一次；E16/E17只计一次，不按训练种子、预算或epoch复制结果。
不计算新的置信区间、显著性检验或专家与学习策略配对差异。
每回合先重置环境再重置专家；专家参数与成功条件保持原样。
完整保存失败、超时，既不筛场景，也不根据成功率门槛调参。
若运行异常，manifest标记failed并保留已完成回合和error.txt；不能把不完整输出当成最终结果。修复运行问题后用新目录重跑。
本脚本不修改论文、原实验文件，不向GitHub或Zenodo上传。
