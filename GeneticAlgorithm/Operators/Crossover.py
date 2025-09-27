from GeneticAlgorithm.GeneticAlgorithm import GeneticAlgorithm
import numpy as np

def sample_parents(parent_count):
    return tuple(np.random.choice(parent_count, size=2, replace=False))

class TwoPointCrossover:
    description = "Two-Point Crossover"

    def run(algorithm: GeneticAlgorithm):
        np.random.seed(algorithm.config.get('rand_seed'))
        POP_SIZE = algorithm.config.get("population_size")
        PARENT_COUNT = len(algorithm.state_data["population"])
        CHILD_COUNT = POP_SIZE - PARENT_COUNT
        children = []

        for _ in range(CHILD_COUNT):
            parent1_idx, parent2_idx = sample_parents(PARENT_COUNT)
            children.append(TwoPointCrossover.crossover(parent1_idx, parent2_idx, algorithm))

        algorithm.state_data["population"] = np.concatenate((
            algorithm.state_data["population"],
            np.array(children)
        ))

    def crossover(parent1_idx, parent2_idx, algorithm):
        shape = algorithm.config.get("dim")
        parent1 = algorithm.state_data["population"][parent1_idx]
        parent2 = algorithm.state_data["population"][parent2_idx]

        # Choose range (open interval)
        idx1 = int(np.random.uniform(0, shape-1))
        idx2 = int(np.random.uniform(idx1+1, shape))
        child_segments = (
            parent1[:idx1],
            parent2[idx1:idx2+1],
            parent1[idx2+1:]
        )

        return np.concatenate(child_segments)


class RandomMaskCrossover:
    description = "Random Mask Crossover"

    def run(algorithm: GeneticAlgorithm):
        np.random.seed(algorithm.config.get('rand_seed'))
        POP_SIZE = algorithm.config.get("population_size")
        PARENT_COUNT = len(algorithm.state_data["population"])
        CHILD_COUNT = POP_SIZE - PARENT_COUNT
        children = []

        for _ in range(CHILD_COUNT):
            parent1_idx, parent2_idx = sample_parents(PARENT_COUNT)
            children.append(RandomMaskCrossover.crossover(parent1_idx, parent2_idx, algorithm))

        algorithm.state_data["population"] = np.concatenate((
            algorithm.state_data["population"],
            np.array(children)
        ))

    def crossover(parent1_idx, parent2_idx, algorithm):
        shape = algorithm.config.get("dim")
        parent1 = algorithm.state_data["population"][parent1_idx]
        parent2 = algorithm.state_data["population"][parent2_idx]
        parents = (parent1, parent2)
        mask = np.random.randint(0, 2, size=(shape,))
        child = []

        for i in range(shape):
            child.append(
                parents[mask[i]][i]
            )
        
        return np.array(child)


class UNDXCrossover:
    description = "UNDX Crossover"

    def run(algorithm: GeneticAlgorithm):
        np.random.seed(algorithm.config.get('rand_seed'))
        POP_SIZE = algorithm.config.get("population_size")
        PARENT_COUNT = len(algorithm.state_data["population"])
        CHILD_COUNT = POP_SIZE - PARENT_COUNT
        children = []

        for _ in range(CHILD_COUNT):
            parent1_idx, parent2_idx = sample_parents(PARENT_COUNT)
            children.append(UNDXCrossover.crossover(parent1_idx, parent2_idx, algorithm))

        algorithm.state_data["population"] = np.concatenate((
            algorithm.state_data["population"],
            np.array(children)
        ))

    def crossover(parent1_idx, parent2_idx, algorithm):
        dim = algorithm.config.get("dim")
        population = algorithm.state_data["population"]

        # Pick three distinct parents
        parent1 = population[parent1_idx]
        parent2 = population[parent2_idx]
        # Ensure parent3 is not parent1 or parent2
        all_indices = list(range(len(population)))
        all_indices.remove(parent1_idx)
        all_indices.remove(parent2_idx)
        parent3_idx = np.random.choice(all_indices)
        parent3 = population[parent3_idx]

        # Midpoint of parent1 and parent2
        mean = 0.5 * (parent1 + parent2)

        # Direction vector between parent1 and parent2
        d = parent2 - parent1
        d_norm = np.linalg.norm(d)

        if d_norm == 0:  # edge case: parents identical
            return mean.copy()

        # Create an orthogonal component using parent3
        v = parent3 - mean
        proj = np.dot(v, d) / (d_norm**2) * d
        e = v - proj
        e_norm = np.linalg.norm(e)
        if e_norm > 0:
            e = e / e_norm
        else:
            # if parent3 lies on the line, pick random orthogonal vector
            rand_vec = np.random.randn(dim)
            e = rand_vec - np.dot(rand_vec, d) / (d_norm**2) * d
            e = e / np.linalg.norm(e)

        # Parameters (from Ono & Kobayashi’s paper)
        sigma_parallel = 0.35   # spread along d
        sigma_orth = 0.35 / np.sqrt(dim)  # spread orthogonal

        # Sample offspring
        alpha = np.random.normal(0, sigma_parallel) * d_norm
        beta = np.random.normal(0, sigma_orth) * d_norm

        child = mean + alpha * (d / d_norm) + beta * e
        return child


