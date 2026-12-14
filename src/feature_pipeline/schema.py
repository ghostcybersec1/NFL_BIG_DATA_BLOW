"""Fixed input and feature contracts shared by batch stages."""
TRADITIONAL = ["combine_height", "combine_weight", "arm_length", "ten_yd_split", "forty", "short_shuttle"]
TRACKING = ["mirror_p90_speed", "mirror_stop_fraction"]
POSITION = ["position_G", "position_T"]
REQUIRED = ["players.csv", "games.csv", "player_play.csv", "combine_results.csv", "combine_tracking.csv"]
