import pandas as pd
import numpy as np

def generate_data(n=500):
    np.random.seed(42)

    data = pd.DataFrame({
        'age': np.random.randint(22, 60, n),
        'experience': np.random.randint(1, 20, n),
        'salary': np.random.randint(20000, 150000, n),
        'training_hours': np.random.randint(10, 100, n),
        'projects_completed': np.random.randint(1, 20, n),
        'department': np.random.choice(['HR', 'IT', 'Sales'], n)
    })

    # Simulated performance score
    score = (
        data['experience'] * 0.3 +
        data['training_hours'] * 0.2 +
        data['projects_completed'] * 0.5
    )

    data['performance'] = pd.qcut(
        score,
        q=3,
        labels=['Low', 'Medium', 'High']
    )

    return data