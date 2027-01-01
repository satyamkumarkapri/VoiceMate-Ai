# VoiceMate AI — Optional AWS Terraform IaC (COST WARNING)

> **IMPORTANT — NO RESOURCES ARE DEPLOYED AUTOMATICALLY.**  
> This Terraform configuration is provided strictly as an optional Module VI Infrastructure-as-Code demonstration.  
> Do **NOT** run `terraform apply` without reviewing AWS pricing and confirming explicit approval.

## Modules Included
- `modules/vpc` — Isolated VPC with public subnet, Internet Gateway, and least-privilege Security Group (restricted SSH CIDR variable).
- `modules/iam` — Least-privilege EC2 IAM role/instance profile allowing read-only ECR pulls (`ecr:GetAuthorizationToken`, `ecr:BatchGetImage`, `ecr:GetDownloadUrlForLayer`). No `AdministratorAccess` or `*` wildcards on write actions.
- `modules/ecr` — Private encrypted (`AES256`) ECR repository with image scanning on push (`scan_on_push = true`) and lifecycle expiration policy.
- `modules/ec2` — Optional single compute instance (`t3.small` default) with encrypted `gp3` root volume and IMDSv2 enforced (`http_tokens = "required"`).

## Estimated Cost Notice (Check AWS Official Calculator Before Deploying)
- VPC / IGW / Security Group / IAM Role: typically \$0 base charge.
- ECR storage: check AWS Free Tier / per-GB monthly rate.
- EC2 `t3.small` + `20 GB gp3` EBS: **paid compute resource** (may exceed Free Tier; stop/destroy promptly after demos using `terraform destroy`).

## Manual Validation Commands
```bash
cd terraform
terraform fmt -check -recursive
terraform init -backend=false
terraform validate
# NEVER run apply without budget approval:
# terraform plan -var="admin_ssh_cidr=YOUR_IP/32"
```
*(Note: Terraform CLI was not installed on this local Windows machine during the build, so static structure is authored for CI/Checkov validation.)*
