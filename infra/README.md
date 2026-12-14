# AWS release plan

The project provides a private ECR repository, a GitHub OIDC publish role, an App Runner ECR access role, and optional API/dashboard App Runner services in [main.tf](main.tf). Terraform has not been applied in this workspace; an AWS account and GitHub repository are required. App Runner, ECR storage, and data transfer can incur charges.

## First deployment

1. Create a GitHub repository with this project on its `main` branch. Keep `data/`, `reports/`, `artifacts/`, `mlruns/`, and credentials out of Git. Set GitHub Actions secret `KAGGLE_API_TOKEN` for the account that accepted the competition rules.
2. Install Terraform 1.6+ and authenticate to your AWS account. From `infra/`, run `terraform init` and `terraform apply -var='github_repository=OWNER/REPO'`. The default `create_services=false` provisions only ECR and IAM. If the AWS account already has the GitHub OIDC provider, supply `-var='existing_oidc_provider_arn=ARN'` to avoid creating a duplicate.
3. Set GitHub Actions repository variables `AWS_REGION` (for example `us-east-1`), `AWS_ROLE_TO_ASSUME` (Terraform output `github_release_role_arn`), and `ECR_REPOSITORY` (`nfl-bdb-2027`). Run the manual **Build and publish evaluated AWS image** workflow from `main`. It downloads competition files into the short-lived runner, runs the validated pipeline and tests, builds an image containing only aggregate references, and pushes `production` plus a commit-SHA tag to private ECR. The GitHub OIDC trust allows only `main` to assume the publish role.
4. Apply Terraform again with `-var='create_services=true'` to create the API service, and optionally `-var='deploy_dashboard=true'` for a second Streamlit service. Terraform outputs their URLs. Future manual release runs update the `production` image and App Runner auto-deploys it. Confirm `/health` and `/model-card` on the API URL and upload a synthetic CSV to the dashboard.

The CI workflow runs code tests and an image smoke test using an explicitly synthetic artifact. It needs no Kaggle or AWS secret. The release workflow requires Kaggle access and AWS OIDC configuration. Review competition rules before publishing any derived data or model artifacts beyond the aggregate research results in the writeup.
