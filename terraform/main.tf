terraform {
  required_version = ">= 1.6.0"
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 5.60"
    }
  }
}

provider "aws" {
  region = var.aws_region
}

module "vpc" {
  source         = "./modules/vpc"
  project_name   = var.project_name
  vpc_cidr       = var.vpc_cidr
  subnet_cidr    = var.subnet_cidr
  admin_ssh_cidr = var.admin_ssh_cidr
}

module "ecr" {
  source       = "./modules/ecr"
  project_name = var.project_name
}

module "iam" {
  source       = "./modules/iam"
  project_name = var.project_name
  ecr_arn      = module.ecr.repository_arn
}

module "ec2" {
  count                 = var.enable_ec2 ? 1 : 0
  source                = "./modules/ec2"
  project_name          = var.project_name
  instance_type         = var.instance_type
  subnet_id             = module.vpc.public_subnet_id
  security_group_id     = module.vpc.app_security_group_id
  instance_profile_name = module.iam.instance_profile_name
  ami_id                = var.ami_id
}
