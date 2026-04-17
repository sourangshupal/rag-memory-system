from __future__ import annotations

from typing import Any

import aws_cdk as cdk
from aws_cdk import CfnTag
from aws_cdk import aws_dlm as dlm
from aws_cdk import aws_ec2 as ec2
from aws_cdk import aws_efs as efs
from aws_cdk import aws_elasticache as elasticache
from aws_cdk import aws_rds as rds
from constructs import Construct

from stacks.security_stack import SecurityStack  # noqa: E402


class DataStack(cdk.Stack):
    """Provisions all stateful backing services for the RAG Memory System.

    Exports:
        aurora_endpoint: Hostname of the Aurora Serverless v2 cluster writer endpoint.
        aurora_secret_arn: ARN of the Secrets Manager secret containing Aurora admin credentials.
        rds_proxy_endpoint: Endpoint of the RDS Proxy (str) or None if proxy is disabled.
        redis_primary_endpoint: Primary endpoint hostname of the ElastiCache Redis replication group.
        efs_filesystem: The EFS FileSystem used for Qdrant persistent storage.
        efs_access_point: The EFS AccessPoint scoped to /qdrant/storage.
        neo4j_instance: The EC2 instance running the Neo4j Docker container.
    """

    def __init__(
        self,
        scope: Construct,
        construct_id: str,
        *,
        config: dict[str, Any],
        vpc: ec2.Vpc,
        security: SecurityStack,
        **kwargs: Any,
    ) -> None:
        super().__init__(scope, construct_id, **kwargs)

        # ── Aurora PostgreSQL Serverless v2 ─────────────────────────────────
        aurora_secret = rds.DatabaseSecret(
            self,
            "AuroraSecret",
            username="postgres",
            encryption_key=security.kms_key,
        )

        cluster = rds.DatabaseCluster(
            self,
            "Aurora",
            engine=rds.DatabaseClusterEngine.aurora_postgres(
                version=rds.AuroraPostgresEngineVersion.VER_16_1
            ),
            serverless_v2_min_capacity=config["aurora"]["min_acu"],
            serverless_v2_max_capacity=config["aurora"]["max_acu"],
            writer=rds.ClusterInstance.serverless_v2("writer"),
            vpc=vpc,
            vpc_subnets=ec2.SubnetSelection(subnet_group_name="private-data"),
            security_groups=[security.aurora_sg],
            storage_encrypted=True,
            storage_encryption_key=security.kms_key,
            backup=rds.BackupProps(
                retention=cdk.Duration.days(config["aurora"]["backup_retention"])
            ),
            deletion_protection=config["aurora"]["deletion_protection"],
            default_database_name="rag_memory",
            credentials=rds.Credentials.from_secret(aurora_secret),
            removal_policy=cdk.RemovalPolicy.SNAPSHOT,
        )

        self.aurora_endpoint: str = cluster.cluster_endpoint.hostname
        self.aurora_secret_arn: str = aurora_secret.secret_arn

        # ── RDS Proxy (conditional) ──────────────────────────────────────────
        self.rds_proxy_endpoint: str | None = None
        if config["aurora"]["rds_proxy"]:
            proxy = rds.DatabaseProxy(
                self,
                "RdsProxy",
                proxy_target=rds.ProxyTarget.from_cluster(cluster),
                secrets=[aurora_secret],
                vpc=vpc,
                vpc_subnets=ec2.SubnetSelection(subnet_group_name="private-data"),
                security_groups=[security.aurora_sg],
                require_tls=True,
                iam_auth=True,
                max_connections_percent=90,
                connection_borrow_timeout=cdk.Duration.seconds(30),
            )
            self.rds_proxy_endpoint = proxy.endpoint

        # ── ElastiCache Redis 7 (Cluster Mode OFF) ───────────────────────────
        redis_subnet_group = elasticache.CfnSubnetGroup(
            self,
            "RedisSubnetGroup",
            description="Redis subnet group",
            subnet_ids=vpc.select_subnets(
                subnet_group_name="private-data"
            ).subnet_ids,
        )

        num_clusters = 1 + config["elasticache"]["num_replicas"]
        redis = elasticache.CfnReplicationGroup(
            self,
            "Redis",
            replication_group_description="RAG Memory session buffer and Celery broker",
            engine="redis",
            engine_version="7.1",
            cache_node_type=config["elasticache"]["node_type"],
            num_cache_clusters=num_clusters,
            automatic_failover_enabled=num_clusters > 1,
            multi_az_enabled=num_clusters > 1,
            at_rest_encryption_enabled=True,
            transit_encryption_enabled=True,
            kms_key_id=security.kms_key.key_id,
            cache_subnet_group_name=redis_subnet_group.ref,
            security_group_ids=[security.redis_sg.security_group_id],
            snapshot_retention_limit=3,
            snapshot_window="03:00-04:00",
        )

        self.redis_primary_endpoint: str = redis.attr_primary_end_point_address

        # ── EFS + Access Point (for Qdrant) ──────────────────────────────────
        filesystem = efs.FileSystem(
            self,
            "QdrantEfs",
            vpc=vpc,
            vpc_subnets=ec2.SubnetSelection(subnet_group_name="private-data"),
            security_group=security.efs_sg,
            encrypted=True,
            kms_key=security.kms_key,
            lifecycle_policy=efs.LifecyclePolicy.AFTER_30_DAYS,
            removal_policy=cdk.RemovalPolicy.RETAIN,
        )

        access_point = filesystem.add_access_point(
            "QdrantAccessPoint",
            path="/qdrant/storage",
            create_acl=efs.Acl(owner_uid="1000", owner_gid="1000", permissions="755"),
            posix_user=efs.PosixUser(uid="1000", gid="1000"),
        )

        self.efs_filesystem: efs.FileSystem = filesystem
        self.efs_access_point: efs.AccessPoint = access_point

        # ── EC2 Neo4j + EBS ──────────────────────────────────────────────────
        amzn_linux = ec2.MachineImage.latest_amazon_linux2023()
        instance_type = ec2.InstanceType(config["neo4j"]["instance_type"])

        neo4j_instance = ec2.Instance(
            self,
            "Neo4jInstance",
            instance_type=instance_type,
            machine_image=amzn_linux,
            vpc=vpc,
            vpc_subnets=ec2.SubnetSelection(subnet_group_name="private-data"),
            security_group=security.neo4j_sg,
            role=security.neo4j_instance_role,
            block_devices=[
                ec2.BlockDevice(
                    device_name="/dev/xvda",
                    volume=ec2.BlockDeviceVolume.ebs(
                        volume_size=config["neo4j"]["ebs_size_gb"],
                        volume_type=ec2.EbsDeviceVolumeType.GP3,
                        iops=3000,
                        throughput=125,
                        encrypted=True,
                        kms_key=security.kms_key,
                    ),
                )
            ],
            user_data=ec2.UserData.for_linux(),
        )

        # User data: install Docker and run Neo4j container
        neo4j_password_from_secret = (
            "$(aws secretsmanager get-secret-value"
            " --secret-id rag-memory/neo4j-password"
            " --region $AWS_DEFAULT_REGION"
            " --query SecretString --output text"
            " | python3 -c \"import sys,json; print(json.load(sys.stdin)['password'])\")"
        )

        neo4j_instance.user_data.add_commands(
            "dnf install -y docker",
            "systemctl enable --now docker",
            f"NEO4J_PASS={neo4j_password_from_secret}",
            "docker run -d --name neo4j --restart unless-stopped"
            " -p 7474:7474 -p 7687:7687"
            " -v /data/neo4j:/data"
            ' -e NEO4J_AUTH="neo4j/$NEO4J_PASS"'
            " -e NEO4J_PLUGINS='[\"apoc\"]'"
            " neo4j:5.18",
        )

        self.neo4j_instance: ec2.Instance = neo4j_instance

        # ── EBS Snapshot DLM Policy (conditional) ────────────────────────────
        if config["neo4j"]["snapshots"]:
            dlm.CfnLifecyclePolicy(
                self,
                "EbsSnapshotPolicy",
                description="Daily Neo4j EBS snapshots",
                execution_role_arn=(
                    f"arn:aws:iam::{self.account}:role/AWSDataLifecycleManagerDefaultRole"
                ),
                state="ENABLED",
                policy_details=dlm.CfnLifecyclePolicy.PolicyDetailsProperty(
                    policy_type="EBS_SNAPSHOT_MANAGEMENT",
                    resource_types=["VOLUME"],
                    target_tags=[CfnTag(key="Service", value="neo4j")],
                    schedules=[
                        dlm.CfnLifecyclePolicy.ScheduleProperty(
                            name="DailySnapshots",
                            create_rule=dlm.CfnLifecyclePolicy.CreateRuleProperty(
                                interval=24,
                                interval_unit="HOURS",
                                times=["02:00"],
                            ),
                            retain_rule=dlm.CfnLifecyclePolicy.RetainRuleProperty(count=14),
                            copy_tags=True,
                        )
                    ],
                ),
            )
            # Tag the Neo4j instance/volume so DLM can target it
            cdk.Tags.of(neo4j_instance).add("Service", "neo4j")
