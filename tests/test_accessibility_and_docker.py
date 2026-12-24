import os
import yaml


def test_accessibility_features_present_in_frontend():
    root = "frontend/src"
    with open(os.path.join(root, "context/AccessibilityContext.tsx"), "r", encoding="utf-8") as f:
        a11y = f.read()
    assert "speechSynthesis" in a11y
    assert "high-contrast" in a11y
    assert "aria-live" in a11y

    with open(os.path.join(root, "components/AppLayout.tsx"), "r", encoding="utf-8") as f:
        layout = f.read()
    assert "Skip to main content" in layout
    assert 'aria-label="Primary navigation"' in layout


def test_docker_compose_and_dockerfiles_exist():
    assert os.path.exists("docker-compose.yml")
    assert os.path.exists("nginx/nginx.conf")
    expected_services = [
        "frontend/Dockerfile",
        "services/api_gateway/Dockerfile",
        "services/auth_service/Dockerfile",
        "services/module1_service/Dockerfile",
        "services/module2_service/Dockerfile",
        "services/module3_service/Dockerfile",
        "services/module4_service/Dockerfile",
    ]
    for path in expected_services:
        assert os.path.exists(path), f"Missing {path}"

    with open("docker-compose.yml", "r", encoding="utf-8") as f:
        compose = yaml.safe_load(f)
    for svc in [
        "mongodb",
        "chromadb",
        "auth_service",
        "module1_service",
        "module2_service",
        "module3_service",
        "module4_service",
        "api_gateway",
        "frontend",
        "nginx",
    ]:
        assert svc in compose["services"]
    # Ensure database ports are not exposed publicly
    assert "ports" not in compose["services"]["mongodb"]
    assert "ports" not in compose["services"]["chromadb"]
