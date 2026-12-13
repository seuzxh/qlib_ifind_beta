---
layout: default
title: Beta 策略开发小组与 Colab
nav_order: 11
---

# Beta 策略开发小组与 Colab

Orca 按任务启动成员。H20 负责数据核验和正式回测。
小组可用 Google Colab 做训练实验。
截至 2026-12-13，H20 已通过授权和额度查询。
小组尚未验证云端训练和加速效果。

## Orca 分工

协调者先确认工作树、提交和数据截止日。
同一文件只指定一名成员写入。
独立审查员不参与被审查的实现。

| 角色 | 职责 | Orca 代理 | 主模型 | 推理强度 | TRAE CN 备用模型 |
|---|---|---|---|---|---|
| 量化金工分析师（组长） | 确定假设、对照和验收标准 | `antigravity` | `gemini-4-neon` | `xhigh` | `trae-cn/kimi-k3.1-pro-max` |
| Qlib 架构助手 | 核对因子、标签和交易规则 | `codex` | `gpt-6-astra` | `high` | `trae-cn/deepseek-V4-Pro` |
| 行情数据助手 | 核对每日成分和数据可得时间 | `claude` | `trae-cn/deepseek-v4.1-flash` | 默认 | `trae-cn/Doubao-Seed-2.1-pro-max` |
| 后端工程师 | 实现重训、回放和账本核对 | `codex` | `gpt-6-astra` | `high` | `trae-cn/glm-5.4-max` |
| 独立审查员 | 复查未来数据、成交和复现证据 | `antigravity` | `claude-opus-5-5` | `high` | `trae-cn/kimi-k3.1-pro-max` |
| GPU 计算工程师 | 验证图形处理器（GPU）和训练环境 | `claude` | `trae-cn/deepseek-v4.1-flash` | 默认 | `trae-cn/minimax-m4-max` |

此表记录派工约定。仓库不会自动创建成员。
协调者用 `orca orchestration run-current` 核对当前任务组。
新会话可按表指定角色、任务范围和验收条件。
派工前用 `orca agent models --agent <代理名>` 核对模型。
主模型不可用时，协调者经 `codex` 手动选用备用模型。
TRAE CN 整体中断时，同源备用模型也可能失效。
小组尚未实测六个角色的完整协作。
Multica 的原小组单独保留。

## Colab 授权和额度

H20 使用 Colab 命令行工具 `0.8.1`。
该环境使用 Google 应用默认凭据（ADC）。
先在目标用户的终端执行只读检查。

```bash
colab --auth=adc whoami
colab --auth=adc sessions
colab --auth=adc usage
```

| 命令 | 核对内容 |
|---|---|
| `whoami` | 账号正确，权限包含 `colaboratory` |
| `sessions` | 服务返回会话列表或明确的空列表 |
| `usage` | 剩余计算单元、每小时消耗和运行实例数 |

若命令提示缺少凭据，先停止派工。
空列表或退出码零均不能单独证明授权成功。
余额不能保证指定型号可用。

仅在首次授权或需要重新授权时执行下列命令。
该操作会替换当前用户的应用默认凭据。
H20 的 `gcloud` 位于 `~/.local/google-cloud-sdk/bin/`。

```bash
~/.local/google-cloud-sdk/bin/gcloud auth application-default login \
  --no-launch-browser --disable-quota-project \
  --scopes=openid,https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/colaboratory
```

在浏览器中核对账号和权限。
授权码只输入发起登录的终端。
登录后重新执行三项只读检查。
禁止将凭据、授权链接或身份输出写入仓库。

## 研究验收

1. H20 冻结代码、输入快照和训练窗口。
   记录依赖版本、文件校验值和基准耗时。
2. 上传数据和申请付费实例前须获得明确授权。
   只传获准的研究数据。禁止上传生产账户资料。
3. 计算工程师记录设备型号和实际使用率。
   分别比较训练耗时和含传输的总耗时。
   回传预测结果后，释放本次申请的实例。
   再查 `sessions` 和 `usage`。
4. H20 使用同一交易规则、样本、预算和费用。
   当日特征仅使用截至 09:40 可得的信息。
   禁止将 09:41 锚定价用作特征。
   对比排名、持仓、涨停禁买率、费用后主动收益和回撤。
5. 独立审查员复核输入、命令、结果和反例。
   每轮记录结论和未验证项。
   保留冻结的生产基线。禁止自动晋升或下单。
