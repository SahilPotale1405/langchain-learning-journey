import sys
import pytubefix

# Make CrewAI's pytube imports use pytubefix
sys.modules["pytube"] = pytubefix

from crewai_tools import YoutubeChannelSearchTool

yt_tool = YoutubeChannelSearchTool(
    youtube_channel_handle="https://www.youtube.com/@krishnaik06"
)