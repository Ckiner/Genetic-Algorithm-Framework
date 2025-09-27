from GeneticAlgorithm.GeneticAlgorithm import GeneticAlgorithm
import numpy as np

def sample_parents(parent_count):
    parent1_idx = int(np.random.uniform(0, parent_count))  # -1 prevents the entire chromosome being crossed-over, which is useless
    if parent1_idx == 0:
        parent2_idx = int(np.random.uniform(1, parent_count))  # P(X=x) = 1/(N-1)
    elif parent1_idx == parent_count - 1:
        parent2_idx = int(np.random.uniform(0, parent_count - 1))  # P(X=x) = 1/(N-1)
    else:
        option1 = int(np.random.uniform(0, parent1_idx))  # Probability of 1/(parent1_idx)
        option2 = int(np.random.uniform(parent1_idx, parent_count))  # Probability of 1/(N-parent1_idx-1)
        random_val = np.random.uniform(0, 1)

        if random_val < (parent1_idx / (parent_count - 1)):
            parent2_idx = option1  # Probability of option1 * parent1_idx / (N-1) = 1/(N-1)
        else:
            parent2_idx = option2  # Probability of option2 *  (1 - (parent1_idx / (N-1))) = 1/(N-1)
    
    return parent1_idx, parent2_idx

def enforceConstraints(lower, upper):
    pass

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


