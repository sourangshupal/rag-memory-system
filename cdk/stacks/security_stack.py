from __future__ import annotations

import json
from typing import Any

import aws_cdk as cdk
from aws_cdk import aws_ec2 as ec2
from aws_cdk import aws_iam as iam
from aws_cdk import aws_kms as kms
from aws_cdk import aws_secretsmanager as sm
from aws_cdk import aws_wafv2 as wafv2
from constructs import Construct


class SecurityStack(cdk.Stack):
    def __init__(
        self,
        scope: Construct,
        construct_id: str,
        *,
        config: dict[str, Any],
        vpc: ec2.Vpc,
        **kwargs: Any,
    ) -> None:
        super().__init__(scope, construct_id, **kwargs)

        # ── KMS key (shared across all encrypted services) ──────────────────
        self.kms_key = kms.Key(
            self,
            "Key",
            description="RAG Memory System encryption key",
            enable_key_rotation=True,
            removal_policy=cdk.RemovalPolicy.RETAIN,
        )

        # ── IAM Roles ───────────────────────────────────────────────────────
        self.ecs_execution_role = iam.Role(
            self,
            "EcsExecutionRole",
            assumed_by=iam.ServicePrincipal("ecs-tasks.amazonaws.com"),
            managed_policies=[
                iam.ManagedPolicy.from_aws_managed_policy_name(
                    "service-role/AmazonECSTaskExecutionRolePolicy"
                )
            ],
        )
        # Allow pulling secrets from Secrets Manager
        self.ecs_execution_role.add_to_policy(
            iam.PolicyStatement(
                actions=["secretsmanager:GetSecretValue"],
                resources=[f"arn:aws:secretsmanager:{self.region}:{self.account}:secret:rag-memory/*"],
            )
        )
        # Allow KMS decrypt for secrets
        self.ecs_execution_role.add_to_policy(
            iam.PolicyStatement(
                actions=["kms:Decrypt"],
                resources=[self.kms_key.key_arn],
            )
        )

        self.api_task_role = iam.Role(
            self,
            "ApiTaskRole",
            assumed_by=iam.ServicePrincipal("ecs-tasks.amazonaws.com"),
        )
        self.api_task_role.add_to_policy(
            iam.PolicyStatement(
                actions=["xray:PutTraceSegments", "xray:PutTelemetryRecords"],
                resources=["*"],
            )
        )
        self.api_task_role.add_to_policy(
            iam.PolicyStatement(
                actions=["cloudwatch:PutMetricData"],
                resources=["*"],
            )
        )

        self.worker_task_role = iam.Role(
            self,
            "WorkerTaskRole",
            assumed_by=iam.ServicePrincipal("ecs-tasks.amazonaws.com"),
        )
        self.worker_task_role.add_to_policy(
            iam.PolicyStatement(
                actions=["xray:PutTraceSegments", "xray:PutTelemetryRecords"],
                resources=["*"],
            )
        )
        self.worker_task_role.add_to_policy(
            iam.PolicyStatement(
                actions=["cloudwatch:PutMetricData"],
                resources=["*"],
            )
        )

        self.neo4j_instance_role = iam.Role(
            self,
            "Neo4jInstanceRole",
            assumed_by=iam.ServicePrincipal("ec2.amazonaws.com"),
            managed_policies=[
                iam.ManagedPolicy.from_aws_managed_policy_name(
                    "AmazonSSMManagedInstanceCore"
                )
            ],
        )

        self.lambda_role = iam.Role(
            self,
            "LambdaQueueMetricRole",
            assumed_by=iam.ServicePrincipal("lambda.amazonaws.com"),
            managed_policies=[
                iam.ManagedPolicy.from_aws_managed_policy_name(
                    "service-role/AWSLambdaVPCAccessExecutionRole"
                )
            ],
        )
        self.lambda_role.add_to_policy(
            iam.PolicyStatement(
                actions=["cloudwatch:PutMetricData"],
                resources=["*"],
            )
        )
        self.lambda_role.add_to_policy(
            iam.PolicyStatement(
                actions=["secretsmanager:GetSecretValue"],
                resources=[f"arn:aws:secretsmanager:{self.region}:{self.account}:secret:rag-memory/redis-url*"],
            )
        )

        # ── Security Groups ─────────────────────────────────────────────────
        self.alb_sg = ec2.SecurityGroup(self, "AlbSg", vpc=vpc, description="ALB security group")
        self.alb_sg.add_ingress_rule(ec2.Peer.any_ipv4(), ec2.Port.tcp(443), "HTTPS from internet")
        self.alb_sg.add_ingress_rule(ec2.Peer.any_ipv4(), ec2.Port.tcp(80), "HTTP redirect")

        self.api_sg = ec2.SecurityGroup(self, "ApiSg", vpc=vpc, description="API ECS tasks")
        self.api_sg.add_ingress_rule(self.alb_sg, ec2.Port.tcp(8000), "From ALB")

        self.worker_sg = ec2.SecurityGroup(self, "WorkerSg", vpc=vpc, description="Celery worker tasks")

        self.aurora_sg = ec2.SecurityGroup(self, "AuroraSg", vpc=vpc, description="Aurora PostgreSQL")
        self.aurora_sg.add_ingress_rule(self.api_sg, ec2.Port.tcp(5432), "From API")
        self.aurora_sg.add_ingress_rule(self.worker_sg, ec2.Port.tcp(5432), "From workers")

        self.redis_sg = ec2.SecurityGroup(self, "RedisSg", vpc=vpc, description="ElastiCache Redis")
        self.redis_sg.add_ingress_rule(self.api_sg, ec2.Port.tcp(6379), "From API")
        self.redis_sg.add_ingress_rule(self.worker_sg, ec2.Port.tcp(6379), "From workers")

        self.qdrant_sg = ec2.SecurityGroup(self, "QdrantSg", vpc=vpc, description="Qdrant vector store")
        self.qdrant_sg.add_ingress_rule(self.api_sg, ec2.Port.tcp(6333), "From API")
        self.qdrant_sg.add_ingress_rule(self.worker_sg, ec2.Port.tcp(6333), "From workers")

        self.neo4j_sg = ec2.SecurityGroup(self, "Neo4jSg", vpc=vpc, description="Neo4j temporal graph")
        self.neo4j_sg.add_ingress_rule(self.api_sg, ec2.Port.tcp(7687), "Bolt from API")
        self.neo4j_sg.add_ingress_rule(self.worker_sg, ec2.Port.tcp(7687), "Bolt from workers")
        self.neo4j_sg.add_ingress_rule(self.api_sg, ec2.Port.tcp(7474), "HTTP browser from API")

        self.efs_sg = ec2.SecurityGroup(self, "EfsSg", vpc=vpc, description="EFS for Qdrant storage")
        self.efs_sg.add_ingress_rule(self.qdrant_sg, ec2.Port.tcp(2049), "NFS from Qdrant")

        self.lambda_sg = ec2.SecurityGroup(self, "LambdaSg", vpc=vpc, description="Celery queue metric Lambda")
        # Allow Lambda to reach Redis
        self.redis_sg.add_ingress_rule(self.lambda_sg, ec2.Port.tcp(6379), "From Lambda metric fn")

        # ── Secrets Manager (placeholder values — operator fills real values) ─
        def _make_secret(name: str, logical_id: str, value: dict[str, str]) -> sm.Secret:
            return sm.Secret(
                self,
                logical_id,
                secret_name=f"rag-memory/{name}",
                secret_object_value={k: cdk.SecretValue.unsafe_plain_text(v) for k, v in value.items()},
                encryption_key=self.kms_key,
            )

        openai_secret = _make_secret("openai-api-key", "OpenAiSecret", {"OPENAI_API_KEY": "CHANGE_ME"})
        db_url_secret = _make_secret("db-url", "DbUrlSecret", {"DATABASE_URL": "CHANGE_ME"})
        redis_url_secret = _make_secret("redis-url", "RedisUrlSecret", {"REDIS_URL": "CHANGE_ME"})
        qdrant_secret = _make_secret("qdrant", "QdrantSecret", {"QDRANT_URL": "CHANGE_ME", "QDRANT_API_KEY": ""})
        neo4j_secret = _make_secret("neo4j-password", "Neo4jSecret", {"password": "CHANGE_ME"})

        # Grant Neo4j EC2 role read access to its secret
        neo4j_secret.grant_read(self.neo4j_instance_role)

        self.openai_secret_arn = openai_secret.secret_arn
        self.db_url_secret_arn = db_url_secret.secret_arn
        self.redis_url_secret_arn = redis_url_secret.secret_arn
        self.qdrant_secret_arn = qdrant_secret.secret_arn
        self.neo4j_secret_arn = neo4j_secret.secret_arn

        # ── WAF WebACL (optional) ────────────────────────────────────────────
        self.waf_acl_arn: str | None = None
        if config.get("waf", False):
            acl = wafv2.CfnWebACL(
                self,
                "WafAcl",
                default_action=wafv2.CfnWebACL.DefaultActionProperty(allow={}),
                scope="REGIONAL",
                visibility_config=wafv2.CfnWebACL.VisibilityConfigProperty(
                    cloud_watch_metrics_enabled=True,
                    metric_name="RagMemoryWaf",
                    sampled_requests_enabled=True,
                ),
                rules=[
                    wafv2.CfnWebACL.RuleProperty(
                        name="AWSCommonRules",
                        priority=1,
                        override_action=wafv2.CfnWebACL.OverrideActionProperty(none={}),
                        statement=wafv2.CfnWebACL.StatementProperty(
                            managed_rule_group_statement=wafv2.CfnWebACL.ManagedRuleGroupStatementProperty(
                                name="AWSManagedRulesCommonRuleSet",
                                vendor_name="AWS",
                            )
                        ),
                        visibility_config=wafv2.CfnWebACL.VisibilityConfigProperty(
                            cloud_watch_metrics_enabled=True,
                            metric_name="AWSCommonRules",
                            sampled_requests_enabled=True,
                        ),
                    ),
                    wafv2.CfnWebACL.RuleProperty(
                        name="AWSKnownBadInputs",
                        priority=2,
                        override_action=wafv2.CfnWebACL.OverrideActionProperty(none={}),
                        statement=wafv2.CfnWebACL.StatementProperty(
                            managed_rule_group_statement=wafv2.CfnWebACL.ManagedRuleGroupStatementProperty(
                                name="AWSManagedRulesKnownBadInputsRuleSet",
                                vendor_name="AWS",
                            )
                        ),
                        visibility_config=wafv2.CfnWebACL.VisibilityConfigProperty(
                            cloud_watch_metrics_enabled=True,
                            metric_name="AWSKnownBadInputs",
                            sampled_requests_enabled=True,
                        ),
                    ),
                    wafv2.CfnWebACL.RuleProperty(
                        name="AWSSqliRules",
                        priority=3,
                        override_action=wafv2.CfnWebACL.OverrideActionProperty(none={}),
                        statement=wafv2.CfnWebACL.StatementProperty(
                            managed_rule_group_statement=wafv2.CfnWebACL.ManagedRuleGroupStatementProperty(
                                name="AWSManagedRulesSQLiRuleSet",
                                vendor_name="AWS",
                            )
                        ),
                        visibility_config=wafv2.CfnWebACL.VisibilityConfigProperty(
                            cloud_watch_metrics_enabled=True,
                            metric_name="AWSSqliRules",
                            sampled_requests_enabled=True,
                        ),
                    ),
                    wafv2.CfnWebACL.RuleProperty(
                        name="RateLimitRule",
                        priority=4,
                        action=wafv2.CfnWebACL.RuleActionProperty(block={}),
                        statement=wafv2.CfnWebACL.StatementProperty(
                            rate_based_statement=wafv2.CfnWebACL.RateBasedStatementProperty(
                                aggregate_key_type="IP",
                                limit=2000,
                            )
                        ),
                        visibility_config=wafv2.CfnWebACL.VisibilityConfigProperty(
                            cloud_watch_metrics_enabled=True,
                            metric_name="RateLimitRule",
                            sampled_requests_enabled=True,
                        ),
                    ),
                ],
            )
            self.waf_acl_arn = acl.attr_arn
