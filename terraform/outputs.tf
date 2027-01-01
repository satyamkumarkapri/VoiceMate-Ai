output "vpc_id" {
  value = module.vpc.vpc_id
}

output "ecr_repository_url" {
  value = module.ecr.repository_url
}

output "iam_role_arn" {
  value = module.iam.role_arn
}

output "ec2_instance_id" {
  value = length(module.ec2) > 0 ? module.ec2[0].instance_id : null
}
