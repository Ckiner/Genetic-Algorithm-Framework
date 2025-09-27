from GeneticAlgorithm.GeneticAlgorithm import GeneticAlgorithm
import numpy as np

class MaxEpochTermination:
    MAX_EPOCH = 1000
    description = f"After {MAX_EPOCH} epochs"

    def run(algorithm: GeneticAlgorithm):
        return algorithm.state_data["time_step"] >= MaxEpochTermination.MAX_EPOCH
    

class MixedTermination:
    MIN_CHANGE = 0.25
    MAX_EPOCH = 1000
    description = f"Change in Max Fitness < {MIN_CHANGE} or after {MAX_EPOCH} epochs"

    def run(algorithm: GeneticAlgorithm):
        # Checks that at least two epochs have ran and that the absolute value of the change between their max fitnesses was less than min_change
        return algorithm.state_data["time_step"] >= MixedTermination.MAX_EPOCH or \
            (algorithm.state_data["time_step"] > 1 and np.abs(algorithm.state_data["stats"][-1]["max_fitness"] - algorithm.state_data["stats"][-2]["max_fitness"]) < MixedTermination.MIN_CHANGE)