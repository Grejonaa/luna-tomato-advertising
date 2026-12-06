
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt



def save_solution_visualization(udp, solution, output_dir):
    """Save a candidate solution and its reconstructed Morse signal."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    objective, spacecraft, mse = udp.fitness(
        solution,
        postprocess=True
    )

    udp.plot_signal(solution)
    figure = plt.gcf()

    figure.savefig(
        output_dir / "candidate_solution_signal.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(figure)

    np.save(
        output_dir / "candidate_solution.npy",
        solution
    )

    print("\nEXPERIMENTAL SOLUTION SAVED")
    print("---------------------------")
    print(f"Image: {output_dir / 'candidate_solution_signal.png'}")
    print(f"Solution: {output_dir / 'candidate_solution.npy'}")
    print("Objective:", float(objective[0]))
    print("Spacecraft:", int(spacecraft))
    print("MSE:", float(mse))
