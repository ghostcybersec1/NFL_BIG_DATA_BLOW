terraform {
  required_version = ">= 1.6.0"
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = ">= 6.0, < 7.0"
    }
  }
}

provider "aws" {
  region = var.aws_region
}

variable "aws_region" {
  type    = string
  default = "us-east-1"
}

variable "github_repository" {
  description = "GitHub owner/repository permitted to publish from main"
  type        = string
}

variable "existing_oidc_provider_arn" {
  description = "Use this if the account already has GitHub's OIDC provider"
  type        = string
  default     = ""
}

variable "create_services" {
  description = "Set true after the first production image has been pushed to ECR"
  type        = bool
  default     = false
}

variable "deploy_dashboard" {
  description = "Create a second paid App Runner service for Streamlit"
  type        = bool
  default     = false
}

resource "aws_ecr_repository" "nfl_bdb" {
  name                 = "nfl-bdb-2027"
  image_tag_mutability = "MUTABLE"
  image_scanning_configuration {
    scan_on_push = true
  }
}

resource "aws_iam_openid_connect_provider" "github" {
  count          = var.existing_oidc_provider_arn == "" ? 1 : 0
  url            = "https://token.actions.githubusercontent.com"
  client_id_list = ["sts.amazonaws.com"]
}

locals {
  github_oidc_arn = var.existing_oidc_provider_arn != "" ? var.existing_oidc_provider_arn : aws_iam_openid_connect_provider.github[0].arn
}

data "aws_iam_policy_document" "github_trust" {
  statement {
    actions = ["sts:AssumeRoleWithWebIdentity"]
    principals {
      type        = "Federated"
      identifiers = [local.github_oidc_arn]
    }
    condition {
      test     = "StringEquals"
      variable = "token.actions.githubusercontent.com:aud"
      values   = ["sts.amazonaws.com"]
    }
    condition {
      test     = "StringEquals"
      variable = "token.actions.githubusercontent.com:sub"
      values   = ["repo:${var.github_repository}:ref:refs/heads/main"]
    }
  }
}

resource "aws_iam_role" "github_release" {
  name               = "nfl-bdb-github-release"
  assume_role_policy = data.aws_iam_policy_document.github_trust.json
}

data "aws_iam_policy_document" "ecr_publish" {
  statement {
    actions   = ["ecr:GetAuthorizationToken"]
    resources = ["*"]
  }
  statement {
    actions = [
      "ecr:BatchCheckLayerAvailability", "ecr:CompleteLayerUpload",
      "ecr:InitiateLayerUpload", "ecr:PutImage", "ecr:UploadLayerPart",
    ]
    resources = [aws_ecr_repository.nfl_bdb.arn]
  }
}

resource "aws_iam_role_policy" "github_publish" {
  role   = aws_iam_role.github_release.id
  policy = data.aws_iam_policy_document.ecr_publish.json
}

data "aws_iam_policy_document" "app_runner_trust" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["build.apprunner.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "app_runner_ecr" {
  name               = "nfl-bdb-apprunner-ecr"
  assume_role_policy = data.aws_iam_policy_document.app_runner_trust.json
}

resource "aws_iam_role_policy_attachment" "app_runner_ecr" {
  role       = aws_iam_role.app_runner_ecr.name
  policy_arn = "arn:aws:iam::aws:policy/service-role/AWSAppRunnerServicePolicyForECRAccess"
}

resource "aws_apprunner_service" "api" {
  count        = var.create_services ? 1 : 0
  service_name = "nfl-bdb-evidence-api"
  source_configuration {
    authentication_configuration {
      access_role_arn = aws_iam_role.app_runner_ecr.arn
    }
    auto_deployments_enabled = true
    image_repository {
      image_identifier      = "${aws_ecr_repository.nfl_bdb.repository_url}:production"
      image_repository_type = "ECR"
      image_configuration {
        port = "8000"
      }
    }
  }
  health_check_configuration {
    protocol = "HTTP"
    path     = "/health"
  }
  depends_on = [aws_iam_role_policy_attachment.app_runner_ecr]
}

resource "aws_apprunner_service" "dashboard" {
  count        = var.create_services && var.deploy_dashboard ? 1 : 0
  service_name = "nfl-bdb-dashboard"
  source_configuration {
    authentication_configuration {
      access_role_arn = aws_iam_role.app_runner_ecr.arn
    }
    auto_deployments_enabled = true
    image_repository {
      image_identifier      = "${aws_ecr_repository.nfl_bdb.repository_url}:production"
      image_repository_type = "ECR"
      image_configuration {
        port          = "8501"
        start_command = "streamlit run src/api/dashboard.py --server.address=0.0.0.0 --server.port=8501 --server.headless=true"
        runtime_environment_variables = {
          NFL_API_URL = "https://${aws_apprunner_service.api[0].service_url}"
        }
      }
    }
  }
  health_check_configuration {
    protocol = "HTTP"
    path     = "/_stcore/health"
  }
  depends_on = [aws_iam_role_policy_attachment.app_runner_ecr]
}

output "ecr_repository" {
  value = aws_ecr_repository.nfl_bdb.repository_url
}

output "github_release_role_arn" {
  value = aws_iam_role.github_release.arn
}

output "api_url" {
  value = var.create_services ? "https://${aws_apprunner_service.api[0].service_url}" : null
}

output "dashboard_url" {
  value = var.create_services && var.deploy_dashboard ? "https://${aws_apprunner_service.dashboard[0].service_url}" : null
}
