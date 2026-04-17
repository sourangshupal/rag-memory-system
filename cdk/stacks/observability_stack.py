from __future__ import annotations

from typing import Any

import aws_cdk as cdk
from aws_cdk import aws_cloudwatch as cloudwatch
from aws_cdk import aws_cloudwatch_actions as cw_actions
from aws_cdk import aws_ecs as ecs
from aws_cdk import aws_logs as logs
from aws_cdk import aws_sns as sns
from aws_cdk import aws_sns_subscriptions as sns_subs
from constructs import Construct
from stacks.compute_stack import ComputeStack  # noqa: E402
from stacks.data_stack import DataStack  # noqa: E402


class ObservabilityStack(cdk.Stack):
    def __init__(
        self,
        scope: Construct,
        construct_id: str,
        *,
        config: dict[str, Any],
        compute: ComputeStack,
        data: DataStack,
        **kwargs: Any,
    ) -> None:
        super().__init__(scope, construct_id, **kwargs)

        env_name = config["env"]
        alerts_email = config["alerts_email"]

        # ── SNS Topic + email subscription ───────────────────────────────────
        alert_topic = sns.Topic(
            self,
            "AlertsTopic",
            topic_name=f"rag-memory-{env_name}-alerts",
            display_name=f"RAG Memory {env_name} Alerts",
        )
        alert_topic.add_subscription(sns_subs.EmailSubscription(alerts_email))

        # ── Helper: create alarm + connect to SNS ─────────────────────────────
        def _alarm(
            alarm_id: str,
            metric: cloudwatch.Metric | cloudwatch.MathExpression,
            threshold: float,
            comparison: cloudwatch.ComparisonOperator,
            evaluation_periods: int,
            alarm_description: str,
        ) -> cloudwatch.Alarm:
            alarm = cloudwatch.Alarm(
                self,
                alarm_id,
                metric=metric,
                threshold=threshold,
                comparison_operator=comparison,
                evaluation_periods=evaluation_periods,
                alarm_description=alarm_description,
                treat_missing_data=cloudwatch.TreatMissingData.NOT_BREACHING,
            )
            alarm.add_alarm_action(cw_actions.SnsAction(alert_topic))
            return alarm

        GT = cloudwatch.ComparisonOperator.GREATER_THAN_THRESHOLD
        LT = cloudwatch.ComparisonOperator.LESS_THAN_THRESHOLD

        # ── Alarm 1: API High Latency (p99 > 3s for 5 min) ───────────────────
        _alarm(
            "ApiHighLatency",
            metric=compute.alb.metric_target_response_time(
                period=cdk.Duration.minutes(1),
                statistic="p99",
            ),
            threshold=3.0,
            comparison=GT,
            evaluation_periods=5,
            alarm_description="ALB target response time P99 > 3s",
        )

        # ── Alarm 2: API High Error Rate (5xx > 1% for 5 min) ─────────────────
        http5xx = compute.alb.metric_http_code_target(
            code=cdk.aws_elasticloadbalancingv2.HttpCodeTarget.TARGET_5XX_COUNT,
            period=cdk.Duration.minutes(1),
            statistic="Sum",
        )
        total_req = compute.alb.metric_request_count(
            period=cdk.Duration.minutes(1),
            statistic="Sum",
        )
        error_rate = cloudwatch.MathExpression(
            expression="(m1 / m2) * 100",
            using_metrics={"m1": http5xx, "m2": total_req},
            label="5xx Error Rate %",
            period=cdk.Duration.minutes(1),
        )
        _alarm(
            "ApiHighErrorRate",
            metric=error_rate,
            threshold=1.0,
            comparison=GT,
            evaluation_periods=5,
            alarm_description="API 5xx error rate > 1%",
        )

        # ── Alarm 3: API Task Count Low ────────────────────────────────────────
        _alarm(
            "ApiTaskLow",
            metric=cloudwatch.Metric(
                namespace="ECS/ContainerInsights",
                metric_name="RunningTaskCount",
                dimensions_map={
                    "ClusterName": compute.ecs_cluster.cluster_name,
                    "ServiceName": compute.api_service.service_name,
                },
                period=cdk.Duration.minutes(1),
                statistic="Minimum",
            ),
            threshold=2.0,
            comparison=LT,
            evaluation_periods=3,
            alarm_description="API running task count below 2",
        )

        # ── Alarm 4: Worker Queue High ─────────────────────────────────────────
        _alarm(
            "WorkerQueueHigh",
            metric=cloudwatch.Metric(
                namespace="RagMemory",
                metric_name="CeleryQueueDepth",
                period=cdk.Duration.minutes(1),
                statistic="Maximum",
            ),
            threshold=500.0,
            comparison=GT,
            evaluation_periods=15,
            alarm_description="Celery queue depth > 500 for 15 min",
        )

        # ── Alarm 5: Aurora High CPU ───────────────────────────────────────────
        _alarm(
            "AuroraHighCpu",
            metric=cloudwatch.Metric(
                namespace="AWS/RDS",
                metric_name="CPUUtilization",
                period=cdk.Duration.minutes(1),
                statistic="Average",
            ),
            threshold=80.0,
            comparison=GT,
            evaluation_periods=10,
            alarm_description="Aurora CPU utilization > 80%",
        )

        # ── Alarm 6: Aurora High Connections ──────────────────────────────────
        _alarm(
            "AuroraHighConnections",
            metric=cloudwatch.Metric(
                namespace="AWS/RDS",
                metric_name="DatabaseConnections",
                period=cdk.Duration.minutes(1),
                statistic="Average",
            ),
            threshold=150.0,
            comparison=GT,
            evaluation_periods=5,
            alarm_description="Aurora database connections > 150",
        )

        # ── Alarm 7: Redis Low Memory ──────────────────────────────────────────
        _alarm(
            "RedisLowMemory",
            metric=cloudwatch.Metric(
                namespace="AWS/ElastiCache",
                metric_name="FreeableMemory",
                period=cdk.Duration.minutes(1),
                statistic="Average",
            ),
            threshold=1_000_000_000.0,  # 1 GB in bytes
            comparison=LT,
            evaluation_periods=10,
            alarm_description="ElastiCache freeable memory < 1 GB",
        )

        # ── Alarm 8: Redis High Connections ───────────────────────────────────
        _alarm(
            "RedisHighConnections",
            metric=cloudwatch.Metric(
                namespace="AWS/ElastiCache",
                metric_name="CurrConnections",
                period=cdk.Duration.minutes(1),
                statistic="Average",
            ),
            threshold=500.0,
            comparison=GT,
            evaluation_periods=5,
            alarm_description="ElastiCache current connections > 500",
        )

        # ── CloudWatch Dashboard ───────────────────────────────────────────────
        dashboard = cloudwatch.Dashboard(
            self,
            "Dashboard",
            dashboard_name=f"RAGMemory-{env_name}",
            period_override=cloudwatch.PeriodOverride.AUTO,
        )

        dashboard.add_widgets(
            cloudwatch.GraphWidget(
                title="API P99 Latency",
                left=[compute.alb.metric_target_response_time(statistic="p99")],
                width=8,
            ),
            cloudwatch.GraphWidget(
                title="API 5xx Error Rate",
                left=[error_rate],
                width=8,
            ),
            cloudwatch.GraphWidget(
                title="API Running Tasks",
                left=[cloudwatch.Metric(
                    namespace="ECS/ContainerInsights",
                    metric_name="RunningTaskCount",
                    dimensions_map={
                        "ClusterName": compute.ecs_cluster.cluster_name,
                        "ServiceName": compute.api_service.service_name,
                    },
                )],
                width=8,
            ),
        )
        dashboard.add_widgets(
            cloudwatch.GraphWidget(
                title="Celery Queue Depth",
                left=[cloudwatch.Metric(
                    namespace="RagMemory",
                    metric_name="CeleryQueueDepth",
                    statistic="Maximum",
                )],
                width=8,
            ),
            cloudwatch.GraphWidget(
                title="Worker Running Tasks",
                left=[cloudwatch.Metric(
                    namespace="ECS/ContainerInsights",
                    metric_name="RunningTaskCount",
                    dimensions_map={
                        "ClusterName": compute.ecs_cluster.cluster_name,
                        "ServiceName": compute.worker_service.service_name,
                    },
                )],
                width=8,
            ),
            cloudwatch.GraphWidget(
                title="Aurora CPU",
                left=[cloudwatch.Metric(
                    namespace="AWS/RDS",
                    metric_name="CPUUtilization",
                    statistic="Average",
                )],
                width=8,
            ),
        )
        dashboard.add_widgets(
            cloudwatch.GraphWidget(
                title="Aurora Connections",
                left=[cloudwatch.Metric(
                    namespace="AWS/RDS",
                    metric_name="DatabaseConnections",
                    statistic="Average",
                )],
                width=8,
            ),
            cloudwatch.GraphWidget(
                title="Redis Freeable Memory",
                left=[cloudwatch.Metric(
                    namespace="AWS/ElastiCache",
                    metric_name="FreeableMemory",
                    statistic="Average",
                )],
                width=8,
            ),
            cloudwatch.GraphWidget(
                title="Redis Connections",
                left=[cloudwatch.Metric(
                    namespace="AWS/ElastiCache",
                    metric_name="CurrConnections",
                    statistic="Average",
                )],
                width=8,
            ),
        )
