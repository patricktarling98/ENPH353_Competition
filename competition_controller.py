# Start the round
#   Load Patrick's driving model and Logan's character CNN once.
#   Wait for the camera, /clock, and the score tracker to be ready.
#   Send team,password,0,NA to /score_tracker and record the start time from /clock.

# Drive throughout the round
#   If the camera feed goes stale or an obstacle blocks the path, choose a full stop.
#   Otherwise, give the newest /camera/image_raw frame to Patrick's model for speed and turn.
#   Send the chosen command to /cmd_vel. Repeat without waiting for the clue reader.

# Read clues in the background
#   When free, take the newest frame you have not checked and look for a blue clueboard.
#   If there is no board, forget the previous read and wait for a new frame.
#   Straighten the board, crop the characters, and use Logan's CNN to read both rows.
#   Map the top row to a clue ID (SIZE is 1). Read the bottom row as text so 0003 stays 0003.
#   Drop spaces. A valid read has a known ID and a value of 1 to 11 letters or digits.
#   If the read is invalid, forget the previous read and try again on a new frame.
#   If two consecutive checked frames give the same ID and value, and this ID is still unsent,
#       send team,password,ID,value to /score_tracker and mark that ID as sent for this round.

# Finish the round
#   Finish after all eight clues are sent and the tunnel visit is done, or just before
#   four minutes have elapsed on /clock. End both jobs and send zero speed and turn to /cmd_vel.
#   After sending any final confirmed clue, leave a 0.2-second gap and send
#   team,password,-1,NA as the last message on /score_tracker.