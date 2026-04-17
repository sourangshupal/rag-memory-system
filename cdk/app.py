#!/usr/bin/env python3
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import aws_cdk as cdk
from aws_cdk import Tags

# Add cdk/ to path so `stacks` package resolves
sys.path.insert(0, str(Path(__file__).parent))

from stacks.network_stack import NetworkStack  # noqa: E402
from stacks.security_stack import SecurityStack  # noqa: E402
from stacks.data_stack import DataStack  # noqa: E402
from stacks.compute_stack import ComputeStack  # noqa: E402
from stacks.observability_stack import ObservabilityStack  # noqa: E402

app = cdk.App()

env_name = app.node.try_get_context("env") or "dev"
config_path = Path(__file__).parent / "config" / f"{env_name}.json"
config: dict = json.loads(config_path.read_text())

account = os.environ.get("CDK_DEFAULT_ACCOUNT") or os.environ.get("AWS_ACCOUNT_ID")
if not account:
    raise RuntimeError("Set CDK_DEFAULT_ACCOUNT or AWS_ACCOUNT_ID before running cdk synth")
region = os.environ.get("CDK_DEFAULT_REGION", "us-east-1")
env = cdk.Environment(account=account, region=region)

# Apply tags to all stacks via the app
Tags.of(app).add("Project", "rag-memory")
Tags.of(app).add("Environment", env_name)

network = NetworkStack(app, f"RagMemory-{env_name}-Network", config=config, env=env)
security = SecurityStack(app, f"RagMemory-{env_name}-Security", config=config, vpc=network.vpc, env=env)
data = DataStack(app, f"RagMemory-{env_name}-Data", config=config, vpc=network.vpc, security=security, env=env)
compute = ComputeStack(app, f"RagMemory-{env_name}-Compute", config=config, vpc=network.vpc, security=security, data=data, env=env)
ObservabilityStack(app, f"RagMemory-{env_name}-Observability", config=config, compute=compute, data=data, env=env)

app.synth()
