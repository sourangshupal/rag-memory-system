#!/usr/bin/env python3
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import aws_cdk as cdk

# Add cdk/ to path so `stacks` package resolves
sys.path.insert(0, str(Path(__file__).parent))

from stacks.network_stack import NetworkStack
from stacks.security_stack import SecurityStack
from stacks.data_stack import DataStack
from stacks.compute_stack import ComputeStack
from stacks.observability_stack import ObservabilityStack

app = cdk.App()

env_name = app.node.try_get_context("env") or "dev"
config_path = Path(__file__).parent / "config" / f"{env_name}.json"
config: dict = json.loads(config_path.read_text())

env = cdk.Environment(
    account=os.environ.get("CDK_DEFAULT_ACCOUNT", os.environ.get("AWS_ACCOUNT_ID", "")),
    region=os.environ.get("CDK_DEFAULT_REGION", "us-east-1"),
)

tags = {"Project": "rag-memory", "Environment": env_name}

network = NetworkStack(app, f"RagMemory-{env_name}-Network", config=config, env=env, tags=tags)
security = SecurityStack(app, f"RagMemory-{env_name}-Security", config=config, vpc=network.vpc, env=env, tags=tags)
data = DataStack(app, f"RagMemory-{env_name}-Data", config=config, vpc=network.vpc, security=security, env=env, tags=tags)
compute = ComputeStack(app, f"RagMemory-{env_name}-Compute", config=config, vpc=network.vpc, security=security, data=data, env=env, tags=tags)
ObservabilityStack(app, f"RagMemory-{env_name}-Observability", config=config, compute=compute, data=data, env=env, tags=tags)

app.synth()
