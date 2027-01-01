variable "aws_region" {
  type        = string
  default     = "ap-south-1"
  description = "Target AWS region."
}

variable "project_name" {
  type    = string
  default = "voicemate-ai"
}

variable "vpc_cidr" {
  type    = string
  default = "10.42.0.0/16"
}

variable "subnet_cidr" {
  type    = string
  default = "10.42.1.0/24"
}

variable "admin_ssh_cidr" {
  type        = string
  default     = "127.0.0.1/32"
  description = "Restrict SSH ingress strictly to your operator IP/32 (never 0.0.0.0/0)."
}

variable "enable_ec2" {
  type        = bool
  default     = false
  description = "Safety gate: disabled by default to prevent accidental paid EC2 provisioning."
}

variable "instance_type" {
  type    = string
  default = "t3.small"
}

variable "ami_id" {
  type        = string
  default     = ""
  description = "Explicit Ubuntu/AL2023 AMI ID required if enable_ec2 = true."
}
