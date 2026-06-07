# 跨云分布式 CNN 训练系统

基于 Parameter Server + 自研 Multi-Paxos 的 ResNet-18 / CIFAR-100 分布式训练系统。3 台 PS（quorum=2）+ 3 台 Worker，采用 Local SGD（K=20）降低公网通信，支持 TLS、Token 鉴权、Head 故障切换与 Web 仪表盘。

## 架构

- **控制面**（50051）：Paxos 共识 + Worker 训练 RPC
- **数据面**（50052）：Head → Backup 参数 delta 同步
- **仪表盘**（8080）：FastAPI + WebSocket 实时状态

## 快速开始（Linux）

### 1. 安装依赖

```bash
cd distributed-training
python3 -m pip install -r requirements.txt
bash proto/compile_proto.sh
```

### 2. 生成 TLS 证书

编辑 `deploy/generate_certs.sh` 中的 IP 列表，然后：

```bash
bash deploy/generate_certs.sh
```

### 3. 配置集群

编辑 `deploy/inventory.yaml`，填入 6 台机器公网 IP 与 `shared_token`。

设置环境变量（示例 PS-0）：

```bash
export NODE_ROLE=ps
export MY_PS_ID=0
export PS_LIST='["1.2.3.4:50051","5.6.7.8:50051","9.10.11.12:50051"]'
export PS_SYNC_LIST='["1.2.3.4:50052","5.6.7.8:50052","9.10.11.12:50052"]'
export SHARED_TOKEN=your-secret-token
export TLS_CA_PATH=./certs/ca.crt
export TLS_CERT_PATH=./certs/ps.crt
export TLS_KEY_PATH=./certs/ps.key
```

Worker 节点：

```bash
export NODE_ROLE=worker
export MY_WORKER_ID=0
export TLS_CERT_PATH=./certs/worker-0.crt
export TLS_KEY_PATH=./certs/worker-0.key
python3 worker/worker_node.py
```

### 4. 部署

```bash
bash deploy/deploy.sh --sync
bash deploy/deploy.sh --start
```

### 5. 访问仪表盘

浏览器打开 `http://<ps-0-ip>:8080`，默认账号 `admin` / `admin123`（可通过环境变量 `DASHBOARD_USER` / `DASHBOARD_PASSWORD` 修改）。

### 6. 混沌测试

```bash
bash chaos/kill_head.sh <head_ip>
bash chaos/partition.sh block <other_ip>
bash chaos/partition.sh unblock <other_ip>
```

## 本地测试

```bash
pytest tests/ -q
```

## 目录结构

```
distributed-training/
├── proto/          # gRPC 定义
├── common/         # 配置、序列化、TLS、鉴权
├── ps/             # PS + Paxos + 聚合
├── worker/         # Local SGD Worker
├── dashboard/      # Web 仪表盘
├── deploy/         # systemd + rsync 部署
├── chaos/          # 故障注入脚本
└── tests/          # 单元/集成测试
```

## 端口与安全组

| 端口  | 用途              |
|-------|-------------------|
| 50051 | Paxos + Training  |
| 50052 | Param Sync        |
| 8080  | Dashboard         |

安全组仅允许集群内 6 个 IP 互相访问上述端口。

## 训练流程

1. Worker 从 Head 拉取全量参数
2. 本地训练 K=20 步
3. 计算 fp16 delta 推送给 Head
4. Head 聚合 delta，Paxos 提交元数据，异步同步 Backup
5. Head 故障时自动选举并 bootstrap 对齐参数
