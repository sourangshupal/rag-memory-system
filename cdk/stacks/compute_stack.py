from __future__ import annotations

import textwrap
from typing import Any

import aws_cdk as cdk
from aws_cdk import aws_applicationautoscaling as appscaling
from aws_cdk import aws_cloudwatch as cloudwatch
from aws_cdk import aws_ec2 as ec2
from aws_cdk import aws_ecr as ecr
from aws_cdk import aws_ecs as ecs
from aws_cdk import aws_elasticloadbalancingv2 as elbv2
from aws_cdk import aws_events as events
from aws_cdk import aws_events_targets as targets
from aws_cdk import aws_iam as iam
from aws_cdk import aws_lambda as lambda_
from aws_cdk import aws_logs as logs
from aws_cdk import aws_secretsmanager as secretsmanager
from aws_cdk import aws_wafv2 as wafv2
from constructs import Construct
from stacks.security_stack import SecurityStack  # noqa: E402
from stacks.data_stack import DataStack  # noqa: E402

# Inline Lambda code for Celery queue depth metric
_QUEUE_METRIC_CODE = textwrap.dedent("""
    import json, os, boto3, urllib.request

    def handler(event, context):
        # Read Redis URL from Secrets Manager
        sm = boto3.client("secretsmanager")
        secret = json.loads(sm.get_secret_value(SecretId=os.environ["REDIS_SECRET_ARN"])["SecretString"])
        redis_url = secret["REDIS_URL"]

        # Parse host and port
        # redis://host:port/db  or  rediss://host:port/db
        from urllib.parse import urlparse
        parsed = urlparse(redis_url)
        host = parsed.hostname
        port = parsed.port or 6379

        # Connect and get queue depth
        import socket, struct
        try:
            s = socket.create_connection((host, port), timeout=5)
            cmd = b"*2\\r\\n$4\\r\\nLLEN\\r\\n$6\\r\\ncelery\\r\\n"
            s.sendall(cmd)
            resp = s.recv(64).decode().strip()
            s.close()
            depth = int(resp.lstrip(":"))
        except Exception as e:
            print(f"Redis connection failed: {e}")
            depth = 0

        cw = boto3.client("cloudwatch")
        cw.put_metric_data(
            Namespace="RagMemory",
            MetricData=[{
                "MetricName": "CeleryQueueDepth",
                "Value": float(depth),
                "Unit": "Count",
            }]
        )
        print(f"Published CeleryQueueDepth={depth}")
""")


class ComputeStack(cdk.Stack):
    def __init__(
        self,
        scope: Construct,
        construct_id: str,
        *,
        config: dict[str, Any],
        vpc: ec2.Vpc,
        security: SecurityStack,
        data: DataStack,
        **kwargs: Any,
    ) -> None:
        super().__init__(scope, construct_id, **kwargs)

        env_name = config["env"]

        # ── ECR Repository ───────────────────────────────────────────────────
        self.ecr_repo = ecr.Repository(
            self,
            "EcrRepo",
            repository_name="rag-memory",
            image_scan_on_push=True,
            lifecycle_rules=[ecr.LifecycleRule(max_image_count=20)],
            removal_policy=cdk.RemovalPolicy.RETAIN,
        )

        # ── ECS Cluster ──────────────────────────────────────────────────────
        self.ecs_cluster = ecs.Cluster(
            self,
            "EcsCluster",
            cluster_name=f"rag-memory-{env_name}",
            vpc=vpc,
            container_insights=True,
            enable_fargate_capacity_providers=True,
        )

        # ── Log Groups ───────────────────────────────────────────────────────
        self.api_log_group = logs.LogGroup(
            self,
            "ApiLogGroup",
            log_group_name=f"/rag-memory/{env_name}/api",
            retention=logs.RetentionDays.ONE_MONTH,
            encryption_key=security.kms_key,
            removal_policy=cdk.RemovalPolicy.DESTROY,
        )
        self.worker_log_group = logs.LogGroup(
            self,
            "WorkerLogGroup",
            log_group_name=f"/rag-memory/{env_name}/worker",
            retention=logs.RetentionDays.ONE_MONTH,
            encryption_key=security.kms_key,
            removal_policy=cdk.RemovalPolicy.DESTROY,
        )
        qdrant_log_group = logs.LogGroup(
            self,
            "QdrantLogGroup",
            log_group_name=f"/rag-memory/{env_name}/qdrant",
            retention=logs.RetentionDays.TWO_WEEKS,
            encryption_key=security.kms_key,
            removal_policy=cdk.RemovalPolicy.DESTROY,
        )

        # ── Build secret references for ECS ─────────────────────────────────
        def _import_secret(logical_id: str, arn: str) -> secretsmanager.ISecret:
            return secretsmanager.Secret.from_secret_complete_arn(self, logical_id, arn)

        app_secrets = {
            "OPENAI_API_KEY": ecs.Secret.from_secrets_manager(
                _import_secret("SecretOpenAI", security.openai_secret_arn),
                "OPENAI_API_KEY",
            ),
            "DATABASE_URL": ecs.Secret.from_secrets_manager(
                _import_secret("SecretDbUrl", security.db_url_secret_arn),
                "DATABASE_URL",
            ),
            "REDIS_URL": ecs.Secret.from_secrets_manager(
                _import_secret("SecretRedisUrl", security.redis_url_secret_arn),
                "REDIS_URL",
            ),
            "QDRANT_URL": ecs.Secret.from_secrets_manager(
                _import_secret("SecretQdrantUrl", security.qdrant_secret_arn),
                "QDRANT_URL",
            ),
            "NEO4J_PASSWORD": ecs.Secret.from_secrets_manager(
                _import_secret("SecretNeo4j", security.neo4j_secret_arn),
                "password",
            ),
        }

        app_env = {
            "ENVIRONMENT": "production",
            "LOG_LEVEL": "INFO",
            "NEO4J_USER": "neo4j",
            "QDRANT_COLLECTION_NAME": "user_memories",
        }

        # ── API Task Definition ───────────────────────────────────────────────
        api_task = ecs.FargateTaskDefinition(
            self,
            "ApiTaskDef",
            cpu=config["api"]["cpu"],
            memory_limit_mib=config["api"]["memory"],
            execution_role=security.ecs_execution_role,
            task_role=security.api_task_role,
        )
        api_task.add_container(
            "api",
            image=ecs.ContainerImage.from_ecr_repository(self.ecr_repo, "latest"),
            environment=app_env,
            secrets=app_secrets,
            logging=ecs.LogDrivers.aws_logs(
                stream_prefix="api",
                log_group=self.api_log_group,
            ),
            port_mappings=[ecs.PortMapping(container_port=8000)],
            health_check=ecs.HealthCheck(
                command=["CMD-SHELL", "curl -f http://localhost:8000/health || exit 1"],
                interval=cdk.Duration.seconds(30),
                timeout=cdk.Duration.seconds(10),
                retries=3,
                start_period=cdk.Duration.seconds(60),
            ),
        )

        # ── Qdrant Task Definition + Service ─────────────────────────────────
        qdrant_task = ecs.FargateTaskDefinition(
            self,
            "QdrantTaskDef",
            cpu=config["qdrant"]["cpu"],
            memory_limit_mib=config["qdrant"]["memory"],
            execution_role=security.ecs_execution_role,
        )
        qdrant_task.add_volume(
            name="qdrant-efs",
            efs_volume_configuration=ecs.EfsVolumeConfiguration(
                file_system_id=data.efs_filesystem.file_system_id,
                transit_encryption="ENABLED",
                authorization_config=ecs.AuthorizationConfig(
                    access_point_id=data.efs_access_point.access_point_id,
                    iam="ENABLED",
                ),
            ),
        )
        qdrant_container = qdrant_task.add_container(
            "qdrant",
            image=ecs.ContainerImage.from_registry("qdrant/qdrant:v1.13.3"),
            logging=ecs.LogDrivers.aws_logs(
                stream_prefix="qdrant",
                log_group=qdrant_log_group,
            ),
            port_mappings=[ecs.PortMapping(container_port=6333)],
            health_check=ecs.HealthCheck(
                command=["CMD", "curl", "-f", "http://localhost:6333/healthz"],
                interval=cdk.Duration.seconds(30),
                retries=3,
            ),
        )
        qdrant_container.add_mount_points(
            ecs.MountPoint(
                container_path="/qdrant/storage",
                source_volume="qdrant-efs",
                read_only=False,
            )
        )
        ecs.FargateService(
            self,
            "QdrantService",
            cluster=self.ecs_cluster,
            task_definition=qdrant_task,
            desired_count=1,
            vpc_subnets=ec2.SubnetSelection(subnet_group_name="private-data"),
            security_groups=[security.qdrant_sg],
            assign_public_ip=False,
        )

        # ── ALB ───────────────────────────────────────────────────────────────
        self.alb = elbv2.ApplicationLoadBalancer(
            self,
            "Alb",
            vpc=vpc,
            internet_facing=True,
            security_group=security.alb_sg,
            vpc_subnets=ec2.SubnetSelection(subnet_type=ec2.SubnetType.PUBLIC),
        )

        target_group = elbv2.ApplicationTargetGroup(
            self,
            "ApiTargetGroup",
            vpc=vpc,
            port=8000,
            protocol=elbv2.ApplicationProtocol.HTTP,
            target_type=elbv2.TargetType.IP,
            health_check=elbv2.HealthCheck(
                path="/health",
                interval=cdk.Duration.seconds(30),
                healthy_threshold_count=2,
                unhealthy_threshold_count=3,
            ),
            deregistration_delay=cdk.Duration.seconds(30),
        )

        # HTTPS listener (certificate ARN from context — optional)
        cert_arn = self.node.try_get_context("acm_cert_arn")
        if cert_arn:
            self.alb.add_listener(
                "HttpsListener",
                port=443,
                protocol=elbv2.ApplicationProtocol.HTTPS,
                certificates=[elbv2.ListenerCertificate.from_arn(cert_arn)],
                default_target_groups=[target_group],
            )
            self.alb.add_redirect(
                source_port=80,
                source_protocol=elbv2.ApplicationProtocol.HTTP,
                target_port=443,
                target_protocol=elbv2.ApplicationProtocol.HTTPS,
            )
        else:
            # HTTP listener for dev/testing when no cert is available
            self.alb.add_listener(
                "HttpListener",
                port=80,
                protocol=elbv2.ApplicationProtocol.HTTP,
                default_target_groups=[target_group],
            )

        # WAF association (if SecurityStack created a WAF ACL)
        if security.waf_acl_arn:
            wafv2.CfnWebACLAssociation(
                self,
                "WafAssociation",
                resource_arn=self.alb.load_balancer_arn,
                web_acl_arn=security.waf_acl_arn,
            )

        # ── API Service ───────────────────────────────────────────────────────
        self.api_service = ecs.FargateService(
            self,
            "ApiService",
            cluster=self.ecs_cluster,
            task_definition=api_task,
            desired_count=config["api"]["min_tasks"],
            vpc_subnets=ec2.SubnetSelection(subnet_group_name="private-app"),
            security_groups=[security.api_sg],
            assign_public_ip=False,
            circuit_breaker=ecs.DeploymentCircuitBreaker(rollback=True),
            deployment_controller=ecs.DeploymentController(
                type=ecs.DeploymentControllerType.ECS
            ),
        )
        self.api_service.attach_to_application_target_group(target_group)

        # API Auto Scaling
        api_scaling = self.api_service.auto_scale_task_count(
            min_capacity=config["api"]["min_tasks"],
            max_capacity=config["api"]["max_tasks"],
        )
        api_scaling.scale_on_cpu_utilization("ApiCpuScaling", target_utilization_percent=70)
        api_scaling.scale_on_request_count(
            "ApiRequestScaling",
            requests_per_target=1000,
            target_group=target_group,
        )

        # ── Worker Task Definition ────────────────────────────────────────────
        worker_task = ecs.FargateTaskDefinition(
            self,
            "WorkerTaskDef",
            cpu=config["worker"]["cpu"],
            memory_limit_mib=config["worker"]["memory"],
            execution_role=security.ecs_execution_role,
            task_role=security.worker_task_role,
        )
        worker_task.add_container(
            "worker",
            image=ecs.ContainerImage.from_ecr_repository(self.ecr_repo, "latest"),
            command=[
                "celery",
                "-A",
                "rag_memory.memory.writeback.celery_app",
                "worker",
                "--loglevel=info",
                "--concurrency=4",
            ],
            environment=app_env,
            secrets=app_secrets,
            logging=ecs.LogDrivers.aws_logs(
                stream_prefix="worker",
                log_group=self.worker_log_group,
            ),
        )

        # ── Worker Service (Fargate Spot or on-demand) ───────────────────────
        if config["worker"]["spot"]:
            self.worker_service = ecs.FargateService(
                self,
                "WorkerService",
                cluster=self.ecs_cluster,
                task_definition=worker_task,
                desired_count=config["worker"]["min_tasks"],
                vpc_subnets=ec2.SubnetSelection(subnet_group_name="private-app"),
                security_groups=[security.worker_sg],
                assign_public_ip=False,
                capacity_provider_strategies=[
                    ecs.CapacityProviderStrategy(capacity_provider="FARGATE_SPOT", weight=4),
                    ecs.CapacityProviderStrategy(capacity_provider="FARGATE", weight=1),
                ],
            )
        else:
            self.worker_service = ecs.FargateService(
                self,
                "WorkerService",
                cluster=self.ecs_cluster,
                task_definition=worker_task,
                desired_count=config["worker"]["min_tasks"],
                vpc_subnets=ec2.SubnetSelection(subnet_group_name="private-app"),
                security_groups=[security.worker_sg],
                assign_public_ip=False,
            )

        # Worker Step Scaling on CeleryQueueDepth
        worker_scaling = self.worker_service.auto_scale_task_count(
            min_capacity=config["worker"]["min_tasks"],
            max_capacity=config["worker"]["max_tasks"],
        )
        worker_scaling.scale_on_metric(
            "CeleryQueueScaling",
            metric=cloudwatch.Metric(
                namespace="RagMemory",
                metric_name="CeleryQueueDepth",
                period=cdk.Duration.minutes(1),
                statistic="Maximum",
            ),
            scaling_steps=[
                appscaling.ScalingInterval(lower=0, upper=0, change=-1),
                appscaling.ScalingInterval(lower=1, upper=49, change=1),
                appscaling.ScalingInterval(lower=50, upper=199, change=2),
                appscaling.ScalingInterval(lower=200, change=4),
            ],
            adjustment_type=appscaling.AdjustmentType.CHANGE_IN_CAPACITY,
            cooldown=cdk.Duration.minutes(5),
        )

        # ── Lambda: Celery queue depth metric publisher ───────────────────────
        metric_fn = lambda_.Function(
            self,
            "QueueMetricFn",
            function_name=f"rag-memory-{env_name}-queue-metric",
            runtime=lambda_.Runtime.PYTHON_3_12,
            handler="index.handler",
            code=lambda_.Code.from_inline(_QUEUE_METRIC_CODE),
            timeout=cdk.Duration.seconds(30),
            vpc=vpc,
            vpc_subnets=ec2.SubnetSelection(subnet_group_name="private-app"),
            security_groups=[security.lambda_sg],
            role=security.lambda_role,
            environment={
                "REDIS_SECRET_ARN": security.redis_url_secret_arn,
            },
            log_retention=logs.RetentionDays.ONE_WEEK,
        )

        # EventBridge rule: run every 1 minute
        rule = events.Rule(
            self,
            "QueueMetricSchedule",
            schedule=events.Schedule.rate(cdk.Duration.minutes(1)),
        )
        rule.add_target(targets.LambdaFunction(metric_fn))

        # ── CloudFormation outputs ────────────────────────────────────────────
        cdk.CfnOutput(
            self,
            "AlbDnsName",
            value=self.alb.load_balancer_dns_name,
            export_name=f"{self.stack_name}-AlbDns",
        )
        cdk.CfnOutput(
            self,
            "EcrRepoUri",
            value=self.ecr_repo.repository_uri,
            export_name=f"{self.stack_name}-EcrRepoUri",
        )
        cdk.CfnOutput(
            self,
            "EcsClusterName",
            value=self.ecs_cluster.cluster_name,
            export_name=f"{self.stack_name}-EcsClusterName",
        )
