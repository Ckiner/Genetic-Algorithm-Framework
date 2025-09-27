from GeneticAlgorithm.GeneticAlgorithm import GeneticAlgorithm
import numpy as np

class ProportionalSelection:
    description = "Proportional Selection"

    # Modified to prefer minimums
    def run(algorithm: GeneticAlgorithm):
        np.random.seed(algorithm.config.get('rand_seed'))
        SELECTION_PERCENTAGE = algorithm.config.get("selection_percent")
        parents = []
        max_cost = np.max(algorithm.state_data["eval_results"])
        inverted_results = max_cost - algorithm.state_data["eval_results"]
        total_fitness = np.sum(inverted_results)

        # Build Roulette wheel
        if total_fitness == 0:
            roulette_interval_right_edges = np.cumsum(np.array([1/algorithm.config.get("population_size") for _ in range(algorithm.config.get("population_size"))]))
        else:
            roulette_interval_right_edges = np.cumsum(inverted_results) / total_fitness

        number_of_selections = int(SELECTION_PERCENTAGE * algorithm.config.get("population_size"))

        # Select parents
        for i in range(number_of_selections):
            random_val = np.random.uniform(0, 1)

            for parent in range(algorithm.config.get("population_size")):
                if roulette_interval_right_edges[parent] > random_val:
                    parents.append(algorithm.state_data["population"][parent])
                    break
        
        algorithm.state_data["population"] = np.array(parents)

class RankSelection:
    description = "Rank Based Selection"

    def run(algorithm: GeneticAlgorithm):
        SELECTION_PERCENTAGE = algorithm.config.get("selection_percent")
        indices = [i for i in range(algorithm.config.get("population_size"))]
        indices.sort(key=lambda i: algorithm.state_data["eval_results"][i])

        number_of_selections = int(SELECTION_PERCENTAGE * algorithm.config.get("population_size"))
        parents = [algorithm.state_data["population"][i] for i in indices[:number_of_selections]]  # choose the highest ranking 'number_of_selection' indices
        algorithm.state_data["population"] = np.array(parents)