variable "project_name" { type = string }
variable "ecr_arn" { type = string }

resource "aws_iam_role" "ec2_app" {
  name = "${var.project_name}-ec2-role"
  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Principal = { Service = "ec2.amazonaws.com" }
      Action    = "sts:AssumeRole"
    }]
  })
}

# Least-privilege: pull-only from single ECR repository
resource "aws_iam_role_policy" "ecr_pull" {
  name = "${var.project_name}-ecr-pull-only"
  role = aws_iam_role.ec2_app.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Effect   = "Allow"
        Action   = ["ecr:GetAuthorizationToken"]
        Resource = "*"
      },
      {
        Effect = "Allow"
        Action = [
          "ecr:BatchCheckLayerAvailability",
          "ecr:GetDownloadUrlForLayer",
          "ecr:BatchGetImage"
        ]
        Resource = var.ecr_arn
      }
    ]
  })
}

resource "aws_iam_instance_profile" "ec2_profile" {
  name = "${var.project_name}-instance-profile"
  role = aws_iam_role.ec2_app.name
}

output "role_arn" { value = aws_iam_role.ec2_app.arn }
output "instance_profile_name" { value = aws_iam_instance_profile.ec2_profile.name }
