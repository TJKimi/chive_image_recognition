"""
Reddit Scraper for Chive Images

Scrapes all submissions from u/F1exican including images and comments.
Comments are saved to help identify where users pointed out irregular cuts.
"""

import os
import json
import requests
from pathlib import Path
from datetime import datetime
from typing import Optional
from dotenv import load_dotenv

try:
    import praw
except ImportError:
    print("Please install praw: pip install praw")
    exit(1)

# Load environment variables
load_dotenv()

# Configuration
TARGET_USER = "F1exican"
DATA_DIR = Path(__file__).parent.parent / "data"
RAW_IMAGES_DIR = DATA_DIR / "raw_images"
METADATA_FILE = DATA_DIR / "metadata.json"


def create_reddit_client() -> praw.Reddit:
    """Create and return a Reddit API client."""
    client_id = os.getenv("REDDIT_CLIENT_ID")
    client_secret = os.getenv("REDDIT_CLIENT_SECRET")
    user_agent = os.getenv("REDDIT_USER_AGENT", "chive_scraper/1.0")

    if not client_id or not client_secret:
        raise ValueError(
            "Missing Reddit API credentials. "
            "Please set REDDIT_CLIENT_ID and REDDIT_CLIENT_SECRET in .env file"
        )

    return praw.Reddit(
        client_id=client_id,
        client_secret=client_secret,
        user_agent=user_agent,
    )


def get_image_url(submission) -> Optional[str]:
    """Extract image URL from a Reddit submission."""
    url = submission.url

    # Direct image links
    if url.endswith((".jpg", ".jpeg", ".png", ".gif")):
        return url

    # Reddit hosted images
    if "i.redd.it" in url:
        return url

    # Imgur direct links
    if "imgur.com" in url and not url.endswith("/"):
        if "i.imgur.com" not in url:
            # Convert imgur.com/xyz to i.imgur.com/xyz.jpg
            img_id = url.split("/")[-1]
            return f"https://i.imgur.com/{img_id}.jpg"
        return url

    # Reddit gallery (multiple images)
    if hasattr(submission, "is_gallery") and submission.is_gallery:
        # Return first image from gallery
        if hasattr(submission, "media_metadata"):
            for item in submission.media_metadata.values():
                if "s" in item and "u" in item["s"]:
                    return item["s"]["u"].replace("&amp;", "&")

    return None


def download_image(url: str, save_path: Path) -> bool:
    """Download an image from URL to the specified path."""
    try:
        response = requests.get(url, timeout=30)
        response.raise_for_status()

        with open(save_path, "wb") as f:
            f.write(response.content)

        return True
    except Exception as e:
        print(f"Failed to download {url}: {e}")
        return False


def extract_comments(submission, limit: int = 100) -> list[dict]:
    """Extract comments from a submission."""
    comments = []

    submission.comments.replace_more(limit=0)  # Skip "load more" links
    for comment in submission.comments.list()[:limit]:
        comments.append(
            {
                "id": comment.id,
                "author": str(comment.author) if comment.author else "[deleted]",
                "body": comment.body,
                "score": comment.score,
                "created_utc": comment.created_utc,
            }
        )

    return comments


def scrape_user_submissions(
    reddit: praw.Reddit, username: str, limit: Optional[int] = None
) -> list[dict]:
    """
    Scrape all submissions from a Reddit user.

    Args:
        reddit: PRAW Reddit client
        username: Reddit username to scrape
        limit: Maximum number of submissions (None for all)

    Returns:
        List of submission metadata dictionaries
    """
    user = reddit.redditor(username)
    submissions_data = []

    print(f"Fetching submissions from u/{username}...")

    for i, submission in enumerate(user.submissions.new(limit=limit)):
        print(f"Processing submission {i + 1}: {submission.title[:50]}...")

        # Get image URL
        image_url = get_image_url(submission)

        # Create submission metadata
        sub_data = {
            "id": submission.id,
            "title": submission.title,
            "url": submission.url,
            "image_url": image_url,
            "score": submission.score,
            "num_comments": submission.num_comments,
            "created_utc": submission.created_utc,
            "created_date": datetime.fromtimestamp(submission.created_utc).isoformat(),
            "subreddit": str(submission.subreddit),
            "permalink": f"https://reddit.com{submission.permalink}",
            "image_downloaded": False,
            "local_image_path": None,
            "comments": [],
        }

        # Download image if available
        if image_url:
            # Create filename from submission ID
            ext = image_url.split(".")[-1].split("?")[0]
            if ext not in ["jpg", "jpeg", "png", "gif"]:
                ext = "jpg"
            filename = f"{submission.id}.{ext}"
            save_path = RAW_IMAGES_DIR / filename

            if download_image(image_url, save_path):
                sub_data["image_downloaded"] = True
                sub_data["local_image_path"] = str(save_path)
                print(f"  Downloaded: {filename}")

        # Extract comments (for training label hints)
        sub_data["comments"] = extract_comments(submission)
        print(f"  Extracted {len(sub_data['comments'])} comments")

        submissions_data.append(sub_data)

    return submissions_data


def save_metadata(data: list[dict], filepath: Path):
    """Save metadata to JSON file."""
    with open(filepath, "w") as f:
        json.dump(data, f, indent=2)
    print(f"Saved metadata to {filepath}")


def main():
    """Main entry point for the scraper."""
    # Create directories
    RAW_IMAGES_DIR.mkdir(parents=True, exist_ok=True)

    # Create Reddit client
    try:
        reddit = create_reddit_client()
    except ValueError as e:
        print(f"Error: {e}")
        print("\nTo set up Reddit API credentials:")
        print("1. Go to https://www.reddit.com/prefs/apps")
        print("2. Create a new 'script' application")
        print("3. Copy .env.example to .env and fill in your credentials")
        return

    # Scrape submissions
    submissions = scrape_user_submissions(reddit, TARGET_USER)

    # Save metadata
    save_metadata(submissions, METADATA_FILE)

    # Print summary
    downloaded = sum(1 for s in submissions if s["image_downloaded"])
    print(f"\n=== Summary ===")
    print(f"Total submissions: {len(submissions)}")
    print(f"Images downloaded: {downloaded}")
    print(f"Metadata saved to: {METADATA_FILE}")


if __name__ == "__main__":
    main()



