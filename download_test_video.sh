#!/bin/bash
# Download the recommended P01 test video using hd-epic-downloader

echo "==========================================="
echo "Downloading HD-EPIC P01 Test Video"
echo "==========================================="
echo ""
echo "Recommended video: P01-20240203-135502"
echo "This video has 401 VQA questions for comprehensive testing"
echo ""

# Check if downloader exists
if [ ! -f "hd-epic-downloader/hd-epic-downloader.py" ]; then
    echo "Cloning HD-EPIC downloader..."
    git clone https://github.com/hd-epic/hd-epic-downloader.git
fi

# Create test_videos directory
mkdir -p test_videos

# Download only the specific test video
echo ""
echo "Downloading P01-20240203-135502 video only..."
echo "This will download ~1-2GB of data"
echo ""

cd hd-epic-downloader
python3 hd-epic-downloader.py ../test_videos --videos --video-id P01-20240203-135502

cd ..

echo ""
echo "==========================================="
echo "Download Complete!"
echo "==========================================="
echo ""
echo "Video saved to: test_videos/HD-EPIC/P01/videos/"
echo ""
echo "Next steps:"
echo "1. Install VLM requirements: pip install -r requirements_vlm.txt"
echo "2. Run pipeline: python process_video_with_vlm.py test_videos/HD-EPIC/P01/videos/P01-20240203-135502.mp4"
