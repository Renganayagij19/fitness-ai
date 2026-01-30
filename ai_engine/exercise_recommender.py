import os
import random

def get_exercises_for_goal(goal, static_path="ui/static/exercises"):
    """
    Returns top 3 exercise image paths from /ui/static/exercises/
    based on user's fitness goal.
    """
    goal = goal.lower()

    # Define keyword mapping
    goal_map = {
        "muscle gain": ["Bench_Press", "Deadlift", "Squat", "Pull_Up", "Bicep_Curl"],
        "weight loss": ["Jump_Rope", "Burpee", "Mountain_Climber", "Air_Bike", "Plank"],
        "maintenance": ["Yoga_Pose", "Stretching", "Walking_Lunge", "Side_Plank"]
    }

    chosen = goal_map.get(goal, goal_map["maintenance"])
    selected_dirs = [d for d in chosen if os.path.exists(os.path.join(static_path, d))]

    if not selected_dirs:
        # fallback — any 3 folders
        all_dirs = [d for d in os.listdir(static_path)
                    if os.path.isdir(os.path.join(static_path, d))]
        selected_dirs = random.sample(all_dirs, min(3, len(all_dirs)))

    image_paths = []
    for folder in selected_dirs[:3]:
        folder_path = os.path.join(static_path, folder)
        imgs = [os.path.join(folder_path, f)
                for f in os.listdir(folder_path)
                if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        if imgs:
            image_paths.append(random.choice(imgs))

    # Convert paths to relative URLs for Streamlit to display
    return [path.replace("ui/", "") for path in image_paths]
