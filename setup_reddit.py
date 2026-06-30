#!/usr/bin/env python3
"""
Interactive script to set up Reddit API credentials.
"""

import os
from pathlib import Path

def setup_reddit_credentials():
    """Interactive setup for Reddit API credentials."""
    print("=" * 50)
    print("Reddit API Credentials Setup")
    print("=" * 50)
    print()
    print("If you haven't created a Reddit app yet:")
    print("1. Go to: https://www.reddit.com/prefs/apps")
    print("2. Click 'create another app...' or 'create app'")
    print("3. Select 'script' as app type")
    print("4. Set redirect URI to: http://localhost:8080")
    print("5. Copy your Client ID and Secret")
    print()
    print("-" * 50)
    print()

    # Get credentials
    client_id = input("Enter your Reddit Client ID: ").strip()
    if not client_id:
        print("Error: Client ID cannot be empty")
        return False

    client_secret = input("Enter your Reddit Client Secret: ").strip()
    if not client_secret:
        print("Error: Client Secret cannot be empty")
        return False

    username = input("Enter your Reddit username (for user agent): ").strip()
    if not username:
        username = "your_username"

    # Create .env file
    env_path = Path(__file__).parent / ".env"
    env_content = f"""# Reddit API Credentials
# Created automatically by setup_reddit.py
REDDIT_CLIENT_ID={client_id}
REDDIT_CLIENT_SECRET={client_secret}
REDDIT_USER_AGENT=chive_scraper/1.0 by {username}
"""

    try:
        with open(env_path, "w") as f:
            f.write(env_content)
        print()
        print("=" * 50)
        print("SUCCESS!")
        print("=" * 50)
        print(f"Created .env file at: {env_path}")
        print()
        print("You can now run the scraper:")
        print("  python src/scraper.py")
        return True
    except Exception as e:
        print(f"Error creating .env file: {e}")
        return False


if __name__ == "__main__":
    setup_reddit_credentials()

