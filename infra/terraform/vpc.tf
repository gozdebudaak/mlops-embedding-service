# The network of the cluster.
#
# Two public subnets in two availability zones, and nothing else: no private
# subnets and no NAT gateway. The nodes get a public address and reach the
# image registry and S3 through the internet gateway. Nothing reaches the
# nodes from outside: their security group (created by EKS) lets in traffic
# from the cluster only.
#
# In production the nodes are in private subnets and go out through a NAT
# gateway or through VPC endpoints. A NAT gateway costs about as much per day
# as one node, which is why an environment of two days does without.

data "aws_availability_zones" "available" {
  state = "available"
}

locals {
  # EKS wants subnets in at least two zones for its control plane.
  azs = slice(data.aws_availability_zones.available.names, 0, 2)
}

resource "aws_vpc" "this" {
  cidr_block = "10.0.0.0/16"

  # Nodes find the cluster, the registry and S3 by name.
  enable_dns_support   = true
  enable_dns_hostnames = true

  tags = {
    Name = "embedding-service"
  }
}

resource "aws_internet_gateway" "this" {
  vpc_id = aws_vpc.this.id

  tags = {
    Name = "embedding-service"
  }
}

# One subnet per zone: 10.0.0.0/24 and 10.0.1.0/24. Every pod gets an address
# of its node's subnet (the VPC CNI plugin), so a subnet has to hold the nodes
# and their pods: 251 addresses each are plenty here.
resource "aws_subnet" "public" {
  for_each = toset(local.azs)

  vpc_id            = aws_vpc.this.id
  availability_zone = each.key
  cidr_block        = cidrsubnet(aws_vpc.this.cidr_block, 8, index(local.azs, each.key))

  # Without a NAT gateway a node needs a public address to pull its image.
  map_public_ip_on_launch = true

  tags = {
    Name = "embedding-service-public-${each.key}"
  }
}

# What makes a subnet "public": its route to the internet gateway.
resource "aws_route_table" "public" {
  vpc_id = aws_vpc.this.id

  route {
    cidr_block = "0.0.0.0/0"
    gateway_id = aws_internet_gateway.this.id
  }

  tags = {
    Name = "embedding-service-public"
  }
}

resource "aws_route_table_association" "public" {
  for_each = aws_subnet.public

  subnet_id      = each.value.id
  route_table_id = aws_route_table.public.id
}
