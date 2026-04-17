# AWS Deployment Architecture

This document describes a production-grade, horizontally scalable deployment of the RAG Memory System on AWS. Every local Docker service maps to a managed AWS equivalent; the goal is operational simplicity at scale with pay-for-use cost characteristics.

---

## Table of Contents

1. [Service Mapping](#1-service-mapping)
2. [Architecture Overview](#2-architecture-overview)
3. [Network Layer](#3-network-layer)
4. [Data Layer](#4-data-layer)
5. [Compute Layer](#5-compute-layer)
6. [Security](#6-security)
7. [Observability](#7-observability)
8. [CI/CD Pipeline](#8-cicd-pipeline)
9. [Scaling Guide](#9-scaling-guide)
10. [Environment Configurations](#10-environment-configurations)
11. [CDK Stack Structure](#11-cdk-stack-structure)
12. [Operational Runbook](#12-operational-runbook)

---

## 1. Service Mapping

| Local service | AWS service | Key decision |
|---|---|---|
| Redis (session buffer + Celery broker) | ElastiCache for Redis 7 (Cluster Mode **OFF**) | Celery's default broker client is incompatible with Redis Cluster — use a single-shard replication group and scale vertically |
| PostgreSQL (asyncpg + LangGraph checkpointer) | Aurora PostgreSQL Serverless v2 + RDS Proxy | Aurora scales 0.5→64 ACU on demand; RDS Proxy absorbs connection storms from ECS task surges |
| Qdrant (vector store) | ECS Fargate task + Amazon EFS | Qdrant works correctly on NFS/EFS; EFS provides durable, multi-AZ persistence without managing disks |
| Neo4j (temporal knowledge graph) | EC2 `r6i.large` + EBS `gp3` (500 GB) | Neo4j explicitly **does not support** NFS/EFS due to transaction lock contention — local SSD-backed EBS is required |
| FastAPI API | ECS Fargate + Application Load Balancer | Stateless service; horizontal auto-scaling from 2 to 10 tasks |
| Celery workers | ECS Fargate (Spot capacity provider) | Async, fault-tolerant workload; Spot reduces worker cost by ~70% |
| OpenAI API | Passthrough via HTTPS | API key stored in Secrets Manager, resolved at container start |

---

## 2. Architecture Overview

### Narrative

The deployment uses a standard three-tier VPC: a public tier for the ALB and NAT Gateways, a private application tier for ECS tasks, and a private data tier for all stateful services. All inter-service communication stays within the VPC. No service in the data tier has a public IP address.

Traffic flow on each chat request:
1. Client → ALB (HTTPS, WAF) in public subnets
2. ALB → ECS API task (HTTP on port 8000) in private-app subnets
3. API task fans out to Redis (session), Qdrant, Neo4j, and Aurora in parallel (retrieve phase)
4. API task calls OpenAI via NAT Gateway (generate phase)
5. Response returns synchronously; Celery write-back tasks are dispatched to Redis queue asynchronously

```mermaid
graph TB
    Internet(["Internet"])

    subgraph VPC["VPC 10.0.0.0/16"]
        subgraph Public["Public Subnets (3 AZs)"]
            ALB["Application Load Balancer\n(HTTPS:443, WAF)"]
            NAT["NAT Gateways\n(one per AZ)"]
        end

        subgraph PrivateApp["Private App Subnets (3 AZs)"]
            API["ECS Fargate\nFastAPI API\n2–10 tasks\n1 vCPU / 2 GB"]
            CEL["ECS Fargate Spot\nCelery Workers\n1–8 tasks\n2 vCPU / 4 GB"]
        end

        subgraph PrivateData["Private Data Subnets (3 AZs)"]
            AURORA["Aurora PostgreSQL\nServerless v2\n0.5–8 ACU\n+ RDS Proxy"]
            REDIS["ElastiCache Redis 7\nr6g.large\nCluster Mode OFF"]
            QDRANT["ECS Fargate\nQdrant\n2 vCPU / 8 GB\n+ EFS Mount"]
            NEO4J["EC2 r6i.large\nNeo4j 5.18\n+ EBS gp3 500 GB"]
        end

        EFS["Amazon EFS\n(Qdrant storage)"]
    end

    subgraph AWS["AWS Managed Services"]
        ECR["Amazon ECR\n(container images)"]
        SM["Secrets Manager\n(API keys, DB creds)"]
        CW["CloudWatch\n(logs, metrics, alarms)"]
        XRAY["AWS X-Ray\n(distributed tracing)"]
    end

    OpenAI(["OpenAI API"])

    Internet -->|HTTPS| ALB
    ALB -->|HTTP 8000| API
    API --> AURORA
    API --> REDIS
    API --> QDRANT
    API --> NEO4J
    API -->|async .delay| REDIS
    CEL -->|subscribe| REDIS
    CEL --> AURORA
    CEL --> QDRANT
    CEL --> NEO4J
    QDRANT --> EFS
    API -->|HTTPS via NAT| OpenAI
    CEL -->|HTTPS via NAT| OpenAI
```

---

## 3. Network Layer

### VPC Design

```
CIDR:  10.0.0.0/16

Public subnets (one per AZ):
  10.0.0.0/24   us-east-1a  — ALB, NAT GW
  10.0.1.0/24   us-east-1b  — ALB, NAT GW
  10.0.2.0/24   us-east-1c  — ALB, NAT GW

Private-app subnets (one per AZ):
  10.0.10.0/24  us-east-1a  — ECS API, ECS Celery
  10.0.11.0/24  us-east-1b  — ECS API, ECS Celery
  10.0.12.0/24  us-east-1c  — ECS API, ECS Celery

Private-data subnets (one per AZ):
  10.0.20.0/24  us-east-1a  — Aurora, ElastiCache, Qdrant ECS, Neo4j EC2
  10.0.21.0/24  us-east-1b  — Aurora replica, ElastiCache replica
  10.0.22.0/24  us-east-1c  — Aurora replica
```

### VPC Endpoints (PrivateLink — no NAT charges for these services)

| Endpoint | Type | Purpose |
|---|---|---|
| `com.amazonaws.*.ecr.api` | Interface | ECS task image pulls |
| `com.amazonaws.*.ecr.dkr` | Interface | ECS task image pulls |
| `com.amazonaws.*.s3` | Gateway | ECR layer storage |
| `com.amazonaws.*.secretsmanager` | Interface | Secret resolution at task start |
| `com.amazonaws.*.ssm` | Interface | Parameter Store + Session Manager |
| `com.amazonaws.*.logs` | Interface | CloudWatch Logs from ECS tasks |
| `com.amazonaws.*.xray` | Interface | X-Ray trace segments |

### DNS

Private hosted zone `rag-memory.internal` with CNAME records:
- `db.rag-memory.internal` → RDS Proxy endpoint
- `cache.rag-memory.internal` → ElastiCache primary endpoint
- `qdrant.rag-memory.internal` → Qdrant ECS service discovery
- `neo4j.rag-memory.internal` → Neo4j EC2 private IP (via Route 53 A record)

---

## 4. Data Layer

### 4.1 Aurora PostgreSQL Serverless v2 + RDS Proxy

```mermaid
graph LR
    API["ECS API Tasks\n(asyncpg pool max=10 per task)"]
    CEL["Celery Workers\n(asyncpg pool max=5 per task)"]
    PROXY["RDS Proxy\n(max_connections=200\nIAM auth)"]
    WRITER["Aurora Writer\nServerless v2\n0.5–8 ACU"]
    READER["Aurora Reader\n(optional, Phase 2)"]

    API --> PROXY
    CEL --> PROXY
    PROXY --> WRITER
    PROXY -.->|read-only| READER
```

**Configuration:**

```yaml
Aurora:
  engine: aurora-postgresql
  engineVersion: "16.1"
  serverlessV2ScalingConfiguration:
    minCapacity: 0.5   # ~$0.06/ACU-hr, scales to 0 after 5 min idle
    maxCapacity: 8     # handles ~200 concurrent connections
  databaseName: rag_memory
  backupRetentionPeriod: 7   # days
  deletionProtection: true   # prod only

RDS Proxy:
  dbProxyName: rag-memory-proxy
  engineFamily: POSTGRESQL
  auth:
    - authScheme: SECRETS
      secretArn: !Ref DbCredentialsSecret
      iamAuth: REQUIRED
  maxConnectionsPercent: 90   # of Aurora max_connections
  connectionBorrowTimeout: 30  # seconds
  requireTLS: true
```

**Why RDS Proxy:** Each ECS API task opens an asyncpg pool of up to 10 connections. At 10 running tasks, that's 100 connections hitting Aurora directly. Add 8 Celery workers at 5 connections each = 140 total. Aurora Serverless v2 at 0.5 ACU supports ~90 max_connections. RDS Proxy multiplexes these down to a steady pool, absorbs connection spikes during scale-out events, and provides IAM authentication for zero-credential-in-env-var access.

**Startup migration:** The FastAPI `lifespan` runs `CREATE TABLE IF NOT EXISTS` on startup. In ECS, only one task runs migrations — use an ECS one-off task in CodePipeline's deploy stage before updating the service.

---

### 4.2 ElastiCache for Redis 7

```yaml
ReplicationGroup:
  replicationGroupDescription: "Session buffer and Celery broker"
  engine: redis
  engineVersion: "7.1"
  cacheNodeType: cache.r6g.large   # 13 GB RAM
  numCacheClusters: 2              # primary + 1 replica (Multi-AZ)
  automaticFailoverEnabled: true
  atRestEncryptionEnabled: true
  transitEncryptionEnabled: true
  snapshotRetentionLimit: 3
  snapshotWindow: "03:00-04:00"
```

**Why Cluster Mode OFF:** Celery uses `LRANGE`, `RPUSH`, `LLEN` on a single key (`celery`). These are not hash-slot-sharded and will fail in Cluster Mode. Single-shard with a replica provides Multi-AZ durability without the cluster incompatibility.

**Key patterns in use:**
- `session:{user_id}:{session_id}` — JSON list of turns, TTL=3600s
- `summary:{session_id}:incremental` — rolling summary, TTL=7200s
- `celery` — Celery task queue (LPUSH/BRPOP)
- `celery-task-meta-*` — Celery result backend

---

### 4.3 Qdrant on ECS Fargate + EFS

```mermaid
graph TB
    subgraph ECS["ECS Fargate Task (private-data subnet)"]
        QD["Qdrant container\nqdrant/qdrant:v1.13.3\n2 vCPU / 8 GB\nport 6333"]
    end

    subgraph EFS["Amazon EFS"]
        AP["Access Point\n/qdrant/storage\nUID 1000 / GID 1000"]
        FS["File System\nLifecycle: IA after 30 days\nEncrypted at rest (KMS)"]
    end

    SD["ECS Service Discovery\nqdrant.rag-memory.internal:6333"]

    QD -->|mount| AP
    AP --> FS
    QD --> SD
```

**Task definition (key fields):**

```json
{
  "cpu": "2048",
  "memory": "8192",
  "mountPoints": [
    {
      "containerPath": "/qdrant/storage",
      "sourceVolume": "qdrant-efs"
    }
  ],
  "volumes": [
    {
      "name": "qdrant-efs",
      "efsVolumeConfiguration": {
        "fileSystemId": "${EFS_ID}",
        "transitEncryption": "ENABLED",
        "authorizationConfig": {
          "accessPointId": "${ACCESS_POINT_ID}",
          "iam": "ENABLED"
        }
      }
    }
  ],
  "healthCheck": {
    "command": ["CMD", "curl", "-f", "http://localhost:6333/healthz"],
    "interval": 30,
    "retries": 3
  }
}
```

**Scaling:** Qdrant is deployed as a single-task ECS service (no horizontal sharding in this architecture). For larger collections, replace with Qdrant Cloud or a multi-node Qdrant cluster on EC2.

---

### 4.4 Neo4j on EC2 + EBS

Neo4j **explicitly does not support NFS mounts** (including EFS) for its data directory due to file locking requirements in its transaction log. EC2 with local EBS is the correct production deployment.

```mermaid
graph LR
    subgraph EC2["EC2 r6i.large (private-data subnet)"]
        N4J["Neo4j 5.18 Community\nDocker: neo4j:5.18\nBolt: 7687\nHTTP: 7474"]
        VOL["/data/neo4j\nEBS gp3 500 GB\n3000 IOPS / 125 MB/s"]
    end

    SSM["SSM Session Manager\n(no SSH, no public IP)"]
    SNAP["EBS Snapshots\n(daily, 14-day retention\nvia Data Lifecycle Manager)"]

    N4J --> VOL
    VOL --> SNAP
    EC2 --- SSM
```

**EC2 user data (bootstrap):**

```bash
#!/bin/bash
# Install Docker
amazon-linux-extras install docker -y
systemctl enable --now docker

# Pull and start Neo4j
docker run -d \
  --name neo4j \
  --restart unless-stopped \
  -p 7474:7474 -p 7687:7687 \
  -v /data/neo4j:/data \
  -e NEO4J_AUTH="neo4j/$(aws secretsmanager get-secret-value \
    --secret-id rag-memory/neo4j-password \
    --query SecretString --output text | jq -r .password)" \
  -e NEO4J_PLUGINS='["apoc"]' \
  neo4j:5.18

# EBS backup via Data Lifecycle Manager — configured via CDK, not user data
```

**IAM permissions for the EC2 role:**
- `secretsmanager:GetSecretValue` on `rag-memory/neo4j-password`
- `ssm:*` (for Session Manager access)

**Backup:** AWS Data Lifecycle Manager policy with:
- Schedule: daily at 02:00 UTC
- Retention: 14 snapshots
- Target: EBS volume tagged `Service=neo4j`

---

## 5. Compute Layer

### 5.1 ECS Cluster

```yaml
ECSCluster:
  clusterName: rag-memory-cluster
  containerInsights: enabled
  capacityProviders:
    - FARGATE
    - FARGATE_SPOT
```

### 5.2 API Service

```yaml
TaskDefinition:
  family: rag-memory-api
  cpu: "1024"        # 1 vCPU
  memory: "2048"     # 2 GB
  networkMode: awsvpc
  requiresCompatibilities: [FARGATE]
  executionRoleArn: !Ref EcsExecutionRole
  taskRoleArn: !Ref ApiTaskRole
  containerDefinitions:
    - name: api
      image: !Sub "${AWS::AccountId}.dkr.ecr.${AWS::Region}.amazonaws.com/rag-memory:${IMAGE_TAG}"
      portMappings: [{containerPort: 8000}]
      environment:
        - name: ENVIRONMENT
          value: production
      secrets:
        - name: OPENAI_API_KEY
          valueFrom: arn:aws:secretsmanager:...:rag-memory/openai-api-key:OPENAI_API_KEY::
        - name: DATABASE_URL
          valueFrom: arn:aws:secretsmanager:...:rag-memory/db-url:DATABASE_URL::
        - name: REDIS_URL
          valueFrom: arn:aws:secretsmanager:...:rag-memory/redis-url:REDIS_URL::
        - name: NEO4J_PASSWORD
          valueFrom: arn:aws:secretsmanager:...:rag-memory/neo4j-password:password::
      logConfiguration:
        logDriver: awslogs
        options:
          awslogs-group: /rag-memory/api
          awslogs-region: !Ref AWS::Region
          awslogs-stream-prefix: api
      healthCheck:
        command: ["CMD-SHELL", "curl -f http://localhost:8000/health || exit 1"]
        interval: 30
        timeout: 10
        retries: 3
        startPeriod: 60

Service:
  serviceName: rag-memory-api
  taskDefinition: rag-memory-api
  desiredCount: 2
  launchType: FARGATE
  deploymentConfiguration:
    minimumHealthyPercent: 100
    maximumPercent: 200
    deploymentCircuitBreaker:
      enable: true
      rollback: true
  loadBalancers:
    - targetGroupArn: !Ref ApiTargetGroup
      containerName: api
      containerPort: 8000
  serviceConnectConfiguration:
    enabled: true
    namespace: rag-memory.internal
```

### 5.3 Celery Worker Service

```yaml
TaskDefinition:
  family: rag-memory-worker
  cpu: "2048"        # 2 vCPU — extraction tasks are CPU-heavy
  memory: "4096"     # 4 GB
  containerDefinitions:
    - name: worker
      image: !Sub "${AWS::AccountId}.dkr.ecr.${AWS::Region}.amazonaws.com/rag-memory:${IMAGE_TAG}"
      command:
        - "celery"
        - "-A"
        - "rag_memory.memory.writeback.celery_app"
        - "worker"
        - "--loglevel=info"
        - "--concurrency=4"
      # same secrets as API task

Service:
  serviceName: rag-memory-worker
  capacityProviderStrategy:
    - capacityProvider: FARGATE_SPOT
      weight: 4       # 80% Spot
    - capacityProvider: FARGATE
      weight: 1       # 20% on-demand (prevents complete interruption)
  desiredCount: 1
```

### 5.4 Auto Scaling

```mermaid
flowchart LR
    subgraph API["API Service Auto Scaling"]
        CPU_API["CloudWatch Metric\nECSService CPUUtilization\nTarget: 70%"]
        REQ["ALB RequestCountPerTarget\nTarget: 1000 req/min/task"]
        SCALE_API["ECS Service\nmin=2 max=10"]
        CPU_API --> SCALE_API
        REQ --> SCALE_API
    end

    subgraph Worker["Worker Service Auto Scaling"]
        LAMBDA["Lambda (every 60s)\nREDIS LLEN celery"]
        CW_METRIC["CloudWatch\nRagMemory/CeleryQueueDepth"]
        STEP["Step Scaling Policy\n0→1 tasks if queue > 0\n+1 task per 50 messages\nmax=8 tasks"]
        LAMBDA --> CW_METRIC
        CW_METRIC --> STEP
    end
```

**Lambda for Celery queue metric:**

```python
import boto3
import redis

def handler(event, context):
    r = redis.Redis.from_url(os.environ["REDIS_URL"])
    queue_depth = r.llen("celery")

    boto3.client("cloudwatch").put_metric_data(
        Namespace="RagMemory",
        MetricData=[{
            "MetricName": "CeleryQueueDepth",
            "Value": queue_depth,
            "Unit": "Count",
        }]
    )
```

Schedule: EventBridge rule `rate(1 minute)`.

### 5.5 Application Load Balancer

```yaml
ALB:
  scheme: internet-facing
  ipAddressType: ipv4
  securityGroups: [!Ref AlbSecurityGroup]
  subnets: !Ref PublicSubnets

Listener:
  port: 443
  protocol: HTTPS
  certificates: [!Ref AcmCertificate]
  defaultActions:
    - type: forward
      targetGroupArn: !Ref ApiTargetGroup

HttpRedirect:
  port: 80
  protocol: HTTP
  defaultActions:
    - type: redirect
      redirectConfig:
        protocol: HTTPS
        statusCode: HTTP_301

TargetGroup:
  protocol: HTTP
  port: 8000
  targetType: ip
  healthCheckPath: /health
  healthCheckIntervalSeconds: 30
  healthyThresholdCount: 2
  deregistrationDelay: 30   # seconds — fast draining for rolling deploys
```

---

## 6. Security

### 6.1 IAM Roles

**ECS Task Execution Role** (used by ECS agent to pull images and inject secrets):

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {"Effect": "Allow", "Action": ["ecr:GetAuthorizationToken", "ecr:BatchGetImage", "ecr:GetDownloadUrlForLayer"], "Resource": "*"},
    {"Effect": "Allow", "Action": ["secretsmanager:GetSecretValue"], "Resource": "arn:aws:secretsmanager:*:*:secret:rag-memory/*"},
    {"Effect": "Allow", "Action": ["logs:CreateLogStream", "logs:PutLogEvents"], "Resource": "arn:aws:logs:*:*:log-group:/rag-memory/*"}
  ]
}
```

**API Task Role** (used by the running container):

```json
{
  "Statement": [
    {"Effect": "Allow", "Action": ["xray:PutTraceSegments", "xray:PutTelemetryRecords"], "Resource": "*"},
    {"Effect": "Allow", "Action": ["cloudwatch:PutMetricData"], "Resource": "*"}
  ]
}
```

**Worker Task Role** (same as API + Celery-specific):

```json
{
  "Statement": [
    {"Effect": "Allow", "Action": ["xray:PutTraceSegments", "xray:PutTelemetryRecords"], "Resource": "*"},
    {"Effect": "Allow", "Action": ["cloudwatch:PutMetricData"], "Resource": "*"}
  ]
}
```

### 6.2 Security Group Matrix

| Source SG | Destination SG | Port | Protocol | Purpose |
|---|---|---|---|---|
| Internet (0.0.0.0/0) | ALB SG | 443 | TCP | HTTPS traffic |
| Internet (0.0.0.0/0) | ALB SG | 80 | TCP | HTTP → HTTPS redirect |
| ALB SG | API SG | 8000 | TCP | ALB → ECS API |
| API SG | Aurora SG | 5432 | TCP | asyncpg + psycopg |
| API SG | Redis SG | 6379 | TCP | Redis session + Celery |
| API SG | Qdrant SG | 6333 | TCP | Vector search |
| API SG | Neo4j SG | 7687 | TCP | Bolt protocol |
| Worker SG | Aurora SG | 5432 | TCP | Write-back facts/prefs |
| Worker SG | Redis SG | 6379 | TCP | Subscribe to task queue |
| Worker SG | Qdrant SG | 6333 | TCP | Mem0 add() |
| Worker SG | Neo4j SG | 7687 | TCP | Graphiti add_episode() |
| VPC CIDR | EFS SG | 2049 | TCP | NFS mount from Qdrant ECS |
| SSM SG | Neo4j EC2 SG | (none) | — | Session Manager (no SSH) |

No security group allows inbound from the internet except the ALB.

### 6.3 Secrets Manager

All secrets are stored in Secrets Manager and referenced by ARN in ECS task definitions. The container runtime resolves them to environment variables at task start — no secret ever appears in source code or CloudFormation parameters.

| Secret name | Keys | Consumers |
|---|---|---|
| `rag-memory/openai-api-key` | `OPENAI_API_KEY` | API, Worker |
| `rag-memory/db-url` | `DATABASE_URL` | API, Worker |
| `rag-memory/redis-url` | `REDIS_URL` | API, Worker, Lambda |
| `rag-memory/qdrant` | `QDRANT_URL`, `QDRANT_API_KEY` | API, Worker |
| `rag-memory/neo4j-password` | `password` | API, Worker, EC2 bootstrap |

**Secret rotation:** Enable automatic rotation for `rag-memory/db-url` using the Aurora Lambda rotation function. RDS Proxy holds the connection during rotation, so application tasks see no interruption.

### 6.4 WAF

Attach `AWS::WAFv2::WebACL` to the ALB with these managed rule groups:

```yaml
Rules:
  - AWSManagedRulesCommonRuleSet   # OWASP Top 10 baseline
  - AWSManagedRulesKnownBadInputsRuleSet
  - AWSManagedRulesSQLiRuleSet     # SQL injection (belt-and-suspenders for the /chat endpoint)
  - RateBasedRule:
      Limit: 2000          # requests per 5 minutes per IP
      Action: BLOCK
```

### 6.5 Encryption

| Data | At rest | In transit |
|---|---|---|
| Aurora | AWS-managed KMS key | TLS 1.2+ enforced via RDS Proxy |
| ElastiCache | `atRestEncryptionEnabled: true` | `transitEncryptionEnabled: true` |
| EFS (Qdrant) | KMS-encrypted at creation | TLS enforced in mount options |
| EBS (Neo4j) | KMS-encrypted at creation | N/A (local) |
| Secrets Manager | KMS default key | HTTPS only |
| CloudWatch Logs | KMS key per log group | HTTPS only |

---

## 7. Observability

### 7.1 CloudWatch Dashboard

Create a single dashboard `RAGMemory-Production` with the following widgets:

| Widget | Metrics | Alarm threshold |
|---|---|---|
| API P99 latency | `ALB TargetResponseTime p99` | > 3000 ms for 5 min |
| API error rate | `ALB HTTPCode_Target_5XX_Count / RequestCount` | > 1% for 5 min |
| API task count | `ECS ServiceTaskCount` (api) | < 2 for 3 min |
| Celery queue depth | `RagMemory/CeleryQueueDepth` | > 500 for 15 min |
| Worker task count | `ECS ServiceTaskCount` (worker) | N/A (informational) |
| Aurora connections | `RDS DatabaseConnections` | > 150 for 5 min |
| Aurora CPU | `RDS CPUUtilization` | > 80% for 10 min |
| Redis memory | `ElastiCache FreeableMemory` | < 1 GB for 10 min |
| Redis connections | `ElastiCache CurrConnections` | > 500 for 5 min |

### 7.2 X-Ray Tracing

Enable X-Ray tracing in the FastAPI app using `aws-xray-sdk`:

```python
# src/rag_memory/main.py additions
from aws_xray_sdk.core import xray_recorder, patch_all
from aws_xray_sdk.ext.fastapi.middleware import XRayMiddleware

patch_all()  # patches httpx, asyncpg, redis
app.add_middleware(XRayMiddleware, recorder=xray_recorder)
```

This produces traces showing the full per-request breakdown: retrieve (Qdrant + Neo4j + Aurora) → RRF fusion → generate (OpenAI).

Add `aws-xray-sdk>=2.12.0` to `pyproject.toml`.

### 7.3 Log Groups

| Service | Log group | Retention |
|---|---|---|
| API | `/rag-memory/api` | 30 days |
| Worker | `/rag-memory/worker` | 30 days |
| Qdrant | `/rag-memory/qdrant` | 14 days |
| Lambda (queue metric) | `/aws/lambda/rag-memory-queue-metric` | 7 days |

Structured JSON logging is enabled by default (Rich + Python logging → JSON in production via `python-json-logger`).

### 7.4 CloudWatch Alarms → SNS

```yaml
AlarmTopic: arn:aws:sns:us-east-1:ACCOUNT:rag-memory-alerts

Alarms:
  - ApiHighLatency:    P99 > 3s for 5 min  → SNS
  - ApiHighErrorRate:  5xx > 1% for 5 min  → SNS
  - WorkerQueueHigh:   queue > 500 for 15 min → SNS (scale-out indicator)
  - AuroraHighCPU:     CPU > 80% for 10 min → SNS
  - RedisLowMemory:    FreeableMemory < 1GB for 10 min → SNS
```

Subscribe the ops email address (`paul.visionai@gmail.com`) and a PagerDuty endpoint to the SNS topic.

---

## 8. CI/CD Pipeline

```mermaid
flowchart LR
    GH["GitHub\nmain branch push"]
    CP["CodePipeline"]
    CB_BUILD["CodeBuild\nBuild & Test"]
    ECR["Amazon ECR\nimage push"]
    CB_MIGRATE["CodeBuild\nRun DB migrations\n(ECS one-off task)"]
    ECS_DEPLOY["ECS Deploy\nrolling update\nAPI + Worker services"]

    GH -->|webhook| CP
    CP --> CB_BUILD
    CB_BUILD -->|docker push| ECR
    ECR --> CB_MIGRATE
    CB_MIGRATE -->|ecs run-task| CB_MIGRATE
    CB_MIGRATE --> ECS_DEPLOY
```

### 8.1 CodeBuild: Build & Test Stage

```yaml
# buildspec-build.yml
version: 0.2
phases:
  install:
    commands:
      - pip install uv
      - uv venv --python 3.12
      - source .venv/bin/activate
      - uv pip install -e ".[dev]"
  pre_build:
    commands:
      - pytest tests/unit/ -v --tb=short
      - ruff check src/
      - aws ecr get-login-password --region $AWS_DEFAULT_REGION |
          docker login --username AWS --password-stdin $ECR_REGISTRY
  build:
    commands:
      - IMAGE_TAG=$(echo $CODEBUILD_RESOLVED_SOURCE_VERSION | cut -c1-8)
      - docker build -t $ECR_REGISTRY/rag-memory:$IMAGE_TAG .
      - docker tag $ECR_REGISTRY/rag-memory:$IMAGE_TAG $ECR_REGISTRY/rag-memory:latest
  post_build:
    commands:
      - docker push $ECR_REGISTRY/rag-memory:$IMAGE_TAG
      - docker push $ECR_REGISTRY/rag-memory:latest
      - printf '[{"name":"api","imageUri":"%s"}]' $ECR_REGISTRY/rag-memory:$IMAGE_TAG > imagedefinitions.json
artifacts:
  files:
    - imagedefinitions.json
    - IMAGE_TAG
```

### 8.2 Migration Stage (ECS one-off task)

```bash
# Run in CodeBuild migration stage
aws ecs run-task \
  --cluster rag-memory-cluster \
  --task-definition rag-memory-api \
  --overrides '{"containerOverrides":[{
    "name":"api",
    "command":["python","-c",
      "import asyncio; from rag_memory.profile.repository import init_pool; from rag_memory.profile.models import run_migrations; from rag_memory.config import get_settings; s=get_settings(); pool=asyncio.run(init_pool(s.database_url)); asyncio.run(run_migrations(pool))"
    ]
  }]}' \
  --launch-type FARGATE \
  --network-configuration "awsvpcConfiguration={subnets=[$PRIVATE_SUBNET],securityGroups=[$API_SG]}" \
  --wait-until-stopped
```

### 8.3 ECS Deploy Stage

Use the standard `ecs-deploy` action with `imagedefinitions.json`. Both the API service and Worker service reference the same image tag.

---

## 9. Scaling Guide

| Metric | Threshold | Action |
|---|---|---|
| API CPU > 70% (5 min) | Target tracking | ECS scale out (+1 task, up to 10) |
| ALB RequestCount/task > 1000/min (5 min) | Target tracking | ECS scale out (+1 task, up to 10) |
| API CPU < 30% (30 min) | Target tracking | ECS scale in (−1 task, min 2) |
| CeleryQueueDepth > 0 (1 min) | Step scaling | Worker +1 task (min 1) |
| CeleryQueueDepth > 50 (2 min) | Step scaling | Worker +2 tasks |
| CeleryQueueDepth > 200 (3 min) | Step scaling | Worker +4 tasks (max 8) |
| CeleryQueueDepth = 0 (10 min) | Step scaling | Worker −1 task (min 1) |
| Aurora ACU > 6 (10 min) | CloudWatch alarm | Page ops; consider read replica |
| Redis memory < 1 GB (10 min) | CloudWatch alarm | Page ops; scale up node type |
| Qdrant EFS size > 400 GB | CloudWatch alarm | Page ops; provision larger EFS throughput |
| Neo4j EBS > 80% full | CloudWatch alarm | Page ops; extend EBS volume |

---

## 10. Environment Configurations

| Parameter | Dev | Staging | Production |
|---|---|---|---|
| Aurora min ACU | 0.5 | 0.5 | 2 |
| Aurora max ACU | 2 | 4 | 8 |
| RDS Proxy | Optional | Yes | Yes |
| ElastiCache node | `cache.t4g.micro` | `cache.r6g.large` | `cache.r6g.large` |
| ElastiCache replicas | 0 | 1 | 1 |
| Qdrant task size | 1 vCPU / 2 GB | 2 vCPU / 4 GB | 2 vCPU / 8 GB |
| Neo4j instance | `t3.medium` | `r6i.large` | `r6i.large` |
| Neo4j EBS | 50 GB | 200 GB | 500 GB |
| API tasks (min/max) | 1/2 | 2/5 | 2/10 |
| Worker tasks (min/max) | 1/2 | 1/4 | 1/8 |
| Worker capacity | On-demand | Spot 80% | Spot 80% |
| WAF | No | Yes | Yes |
| Multi-AZ | No | Yes | Yes |
| Deletion protection | No | No | Yes |
| Backup retention | 1 day | 3 days | 7 days |
| EBS snapshots | No | 7 days | 14 days |
| **Estimated cost/month** | **~$350–450** | **~$700–900** | **~$2,200–2,800** |

**Cost breakdown (production):**

| Service | Monthly estimate |
|---|---|
| Aurora Serverless v2 (avg 4 ACU × 730h) | ~$380 |
| RDS Proxy | ~$25 |
| ElastiCache `r6g.large` × 2 (primary + replica) | ~$220 |
| ECS Fargate API (2–10 tasks, avg 4) | ~$120 |
| ECS Fargate Spot Workers (avg 2 tasks) | ~$40 |
| EC2 `r6i.large` (Neo4j) | ~$115 |
| EBS `gp3` 500 GB | ~$40 |
| EFS (Qdrant, avg 50 GB) | ~$15 |
| ALB | ~$25 |
| NAT Gateway (3 AZs, ~100 GB/month) | ~$110 |
| ECR, Secrets Manager, CloudWatch | ~$30 |
| WAF | ~$25 |
| **Total** | **~$1,145–1,200** |

> Note: OpenAI API costs are workload-dependent and not included. At 10,000 chat turns/day using `gpt-4o-mini` + `text-embedding-3-large`, expect ~$80–150/month additional.

---

## 11. CDK Stack Structure

Five CDK stacks with clear dependency ordering:

```mermaid
graph TD
    NET["NetworkStack\nVPC, subnets, NAT GWs\nVPC endpoints, DNS zone"]
    SEC["SecurityStack\nIAM roles, SGs\nSecrets Manager, KMS, WAF\ndepends on: NetworkStack"]
    DATA["DataStack\nAurora + RDS Proxy\nElastiCache\nEFS + access point\nNeo4j EC2 + EBS\ndepends on: NetworkStack, SecurityStack"]
    COMPUTE["ComputeStack\nECS cluster + services\nALB + target groups\nAuto scaling policies\nCelery metric Lambda\ndepends on: NetworkStack, SecurityStack, DataStack"]
    OPS["ObservabilityStack\nCloudWatch dashboard\nAlarms + SNS topic\nX-Ray groups\ndepends on: ComputeStack"]

    NET --> SEC
    SEC --> DATA
    DATA --> COMPUTE
    COMPUTE --> OPS
```

**CDK directory layout:**

```
cdk/
├── app.py                     ← CDK app entry point
├── stacks/
│   ├── network_stack.py
│   ├── security_stack.py
│   ├── data_stack.py
│   ├── compute_stack.py
│   └── observability_stack.py
└── config/
    ├── dev.json
    ├── staging.json
    └── prod.json
```

**Deploy commands:**

```bash
cd cdk
pip install aws-cdk-lib constructs

# Bootstrap (first time per account/region)
cdk bootstrap aws://ACCOUNT/us-east-1

# Deploy all stacks in dependency order
cdk deploy --all --context env=prod

# Deploy a single stack
cdk deploy DataStack --context env=staging
```

---

## 12. Operational Runbook

### 12.1 Initial Deployment

```bash
# 1. Bootstrap CDK
cdk bootstrap aws://$(aws sts get-caller-identity --query Account --output text)/us-east-1

# 2. Deploy infrastructure (takes ~20 minutes on first run)
cd cdk && cdk deploy --all --context env=prod --require-approval never

# 3. Push first image manually (CodePipeline handles subsequent deploys)
ECR_REGISTRY=$(aws ecr describe-repositories --repository-names rag-memory --query 'repositories[0].repositoryUri' --output text)
aws ecr get-login-password | docker login --username AWS --password-stdin $ECR_REGISTRY
docker build -t $ECR_REGISTRY/rag-memory:initial .
docker push $ECR_REGISTRY/rag-memory:initial

# 4. Trigger first service update
aws ecs update-service --cluster rag-memory-cluster --service rag-memory-api --force-new-deployment
aws ecs update-service --cluster rag-memory-cluster --service rag-memory-worker --force-new-deployment

# 5. Wait for stable
aws ecs wait services-stable --cluster rag-memory-cluster --services rag-memory-api rag-memory-worker

# 6. Verify
ALB_DNS=$(aws elbv2 describe-load-balancers --names rag-memory-alb --query 'LoadBalancers[0].DNSName' --output text)
curl https://$ALB_DNS/health
```

### 12.2 Rolling Deploy (normal path)

Push to `main`. CodePipeline automatically:
1. Builds and tests
2. Pushes image to ECR
3. Runs database migrations as a one-off ECS task
4. Updates both services with rolling deployment (zero downtime)

### 12.3 Emergency Rollback

```bash
# Get previous task definition revision
PREV_REV=$(aws ecs describe-services \
  --cluster rag-memory-cluster \
  --services rag-memory-api \
  --query 'services[0].deployments[-1].taskDefinition' \
  --output text | awk -F: '{print $NF-1}')

# Roll back API service
aws ecs update-service \
  --cluster rag-memory-cluster \
  --service rag-memory-api \
  --task-definition rag-memory-api:$PREV_REV

# Roll back Worker service
aws ecs update-service \
  --cluster rag-memory-cluster \
  --service rag-memory-worker \
  --task-definition rag-memory-worker:$PREV_REV
```

### 12.4 Celery Queue Drain (before maintenance)

```bash
# Connect to Redis via SSM port-forwarding
aws ssm start-session \
  --target $(aws ec2 describe-instances --filters "Name=tag:Name,Values=rag-memory-bastion" \
    --query 'Reservations[0].Instances[0].InstanceId' --output text) \
  --document-name AWS-StartPortForwardingSessionToRemoteHost \
  --parameters '{"host":["cache.rag-memory.internal"],"portNumber":["6379"],"localPortNumber":["6379"]}'

# In another terminal — check queue depth
redis-cli -p 6379 LLEN celery

# Scale workers down only when queue is 0
aws ecs update-service --cluster rag-memory-cluster --service rag-memory-worker --desired-count 0
```

### 12.5 Neo4j Backup (manual)

```bash
# Connect via SSM Session Manager (no SSH key required)
aws ssm start-session --target INSTANCE_ID

# Inside the instance
docker exec neo4j neo4j-admin database dump neo4j \
  --to-path=/tmp/neo4j-backup-$(date +%Y%m%d).dump

# Upload to S3
aws s3 cp /tmp/neo4j-backup-$(date +%Y%m%d).dump \
  s3://rag-memory-backups/neo4j/neo4j-backup-$(date +%Y%m%d).dump
```

### 12.6 Connecting to Services Locally (via SSM port forwarding)

```bash
# PostgreSQL (via RDS Proxy)
aws ssm start-session --target BASTION_ID \
  --document-name AWS-StartPortForwardingSessionToRemoteHost \
  --parameters '{"host":["db.rag-memory.internal"],"portNumber":["5432"],"localPortNumber":["5432"]}'
# Then: psql postgresql://postgres:$PW@localhost:5432/rag_memory

# Redis
aws ssm start-session --target BASTION_ID \
  --document-name AWS-StartPortForwardingSessionToRemoteHost \
  --parameters '{"host":["cache.rag-memory.internal"],"portNumber":["6379"],"localPortNumber":["6379"]}'
# Then: redis-cli -p 6379

# Qdrant dashboard
aws ssm start-session --target BASTION_ID \
  --document-name AWS-StartPortForwardingSessionToRemoteHost \
  --parameters '{"host":["qdrant.rag-memory.internal"],"portNumber":["6333"],"localPortNumber":["6333"]}'
# Then: open http://localhost:6333/dashboard

# Neo4j browser
aws ssm start-session --target NEO4J_INSTANCE_ID \
  --document-name AWS-StartPortForwardingSession \
  --parameters '{"portNumber":["7474"],"localPortNumber":["7474"]}'
# Then: open http://localhost:7474
```

> **Note:** A small EC2 `t3.micro` "bastion" instance (no public IP, SSM-accessible only) in a private-app subnet is useful for these port-forwarding sessions. No SSH keys are needed — SSM Session Manager provides authenticated access via IAM.
