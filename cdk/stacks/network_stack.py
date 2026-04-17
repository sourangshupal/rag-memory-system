from __future__ import annotations

from typing import Any

import aws_cdk as cdk
from aws_cdk import aws_ec2 as ec2
from aws_cdk import aws_route53 as route53
from constructs import Construct


class NetworkStack(cdk.Stack):
    def __init__(
        self,
        scope: Construct,
        construct_id: str,
        *,
        config: dict[str, Any],
        **kwargs: Any,
    ) -> None:
        super().__init__(scope, construct_id, **kwargs)

        nat_gateways = 3 if config.get("multi_az", False) else 1

        self.vpc = ec2.Vpc(
            self,
            "Vpc",
            ip_addresses=ec2.IpAddresses.cidr("10.0.0.0/16"),
            max_azs=3,
            nat_gateways=nat_gateways,
            subnet_configuration=[
                ec2.SubnetConfiguration(
                    name="public",
                    subnet_type=ec2.SubnetType.PUBLIC,
                    cidr_mask=24,
                ),
                ec2.SubnetConfiguration(
                    name="private-app",
                    subnet_type=ec2.SubnetType.PRIVATE_WITH_EGRESS,
                    cidr_mask=24,
                ),
                ec2.SubnetConfiguration(
                    name="private-data",
                    subnet_type=ec2.SubnetType.PRIVATE_WITH_EGRESS,
                    cidr_mask=24,
                ),
            ],
        )

        # VPC endpoint security group — allows HTTPS from within VPC
        endpoint_sg = ec2.SecurityGroup(
            self,
            "VpcEndpointSg",
            vpc=self.vpc,
            description="Security group for VPC interface endpoints",
            allow_all_outbound=False,
        )
        endpoint_sg.add_ingress_rule(
            peer=ec2.Peer.ipv4(self.vpc.vpc_cidr_block),
            connection=ec2.Port.tcp(443),
            description="HTTPS from within VPC",
        )

        private_app_subnets = ec2.SubnetSelection(subnet_group_name="private-app")

        # Interface VPC endpoints
        for name, service in [
            ("EcrApi", ec2.InterfaceVpcEndpointAwsService.ECR),
            ("EcrDkr", ec2.InterfaceVpcEndpointAwsService.ECR_DOCKER),
            ("SecretsManager", ec2.InterfaceVpcEndpointAwsService.SECRETS_MANAGER),
            ("Ssm", ec2.InterfaceVpcEndpointAwsService.SSM),
            ("CloudwatchLogs", ec2.InterfaceVpcEndpointAwsService.CLOUDWATCH_LOGS),
            ("XRay", ec2.InterfaceVpcEndpointAwsService.XRAY),
        ]:
            ec2.InterfaceVpcEndpoint(
                self,
                f"Endpoint{name}",
                vpc=self.vpc,
                service=service,
                subnets=private_app_subnets,
                security_groups=[endpoint_sg],
                private_dns_enabled=True,
            )

        # Gateway endpoint for S3 (free)
        self.vpc.add_gateway_endpoint(
            "S3Endpoint",
            service=ec2.GatewayVpcEndpointAwsService.S3,
        )

        # Private hosted zone
        self.hosted_zone = route53.PrivateHostedZone(
            self,
            "HostedZone",
            zone_name="rag-memory.internal",
            vpc=self.vpc,
        )

        # Subnet selections for downstream stacks
        self.private_app_subnets = ec2.SubnetSelection(subnet_group_name="private-app")
        self.private_data_subnets = ec2.SubnetSelection(subnet_group_name="private-data")

        # Outputs
        cdk.CfnOutput(
            self,
            "VpcId",
            value=self.vpc.vpc_id,
            export_name=f"{self.stack_name}-VpcId",
        )
        cdk.CfnOutput(
            self,
            "HostedZoneId",
            value=self.hosted_zone.hosted_zone_id,
            export_name=f"{self.stack_name}-HostedZoneId",
        )
