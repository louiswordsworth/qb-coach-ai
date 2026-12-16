# LinkedIn post

Video: [`qb_coach_linkedin.mp4`](qb_coach_linkedin.mp4) (44 s, square, AI voiceover, captioned for sound-off viewing)

---

I built an AI quarterback coach 🏈

At uni I play American football, so I wanted to build something I could actually use at training.

It takes an ordinary phone video of a throw, tracks the quarterback's body with pose estimation, and checks one detail that decides whether a pass holds its spiral: whether the hand sits behind the ball in a "C" shape, or under it in a "U". A U tips the nose of the ball up, so the wind pushes it off line.

The hardest part wasn't the AI, it was real footage. Our training clips were handheld, filmed at night under floodlights, from every angle, with other players running through the shot. One was even upside down. So I rebuilt the tool to:
🔹 measure from 3D body pose, so the camera angle doesn't matter
🔹 follow the right player through a crowd
🔹 undo camera panning and shake
🔹 say "not assessed" instead of guessing when it can't see clearly

Tested on 28 real training clips, it found every throw, typically within 0.04 seconds of the actual release.

Next step: getting our coach to label throws so the feedback is calibrated against real coaching, not my best guesses.

Built with Python, MediaPipe and OpenCV. Code's on GitHub: https://github.com/louiswordsworth/qb-coach-ai

#ComputerVision #Python #MachineLearning #AmericanFootball #UniversityOfManchester #StudentDeveloper
