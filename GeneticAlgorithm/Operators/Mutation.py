from GeneticAlgorithm.GeneticAlgorithm import GeneticAlgorithm
import numpy as np


class GaussianMutation:
    description = "Gaussian Mutation"

    def run(algorithm: GeneticAlgorithm):
        np.random.seed(algorithm.config.get('rand_seed'))
        mutation_prob = algorithm.config.get('mut_prob')
        gene_mutation_prob = algorithm.config.get('gene_mut_prob')
        mut_strength = algorithm.config.get('mut_strength')

        dim = algorithm.config.get('dim')
        lower_bound, upper_bound = algorithm.config.get("solution_constraint")

        for x in algorithm.state_data["population"]:
            if np.random.uniform(0, 1) >= mutation_prob:
                continue
            
            for j in range(dim):
                if np.random.uniform(0, 1) >= gene_mutation_prob:
                    continue
                
                noise = np.random.normal(0, 1) * mut_strength
                new_gene = np.clip(x[j] + noise, lower_bound, upper_bound)
                x[j] = new_gene
                


class UniformRandomResetMutation:
    description = "Uniform Random Reset Mutation"

    def run(algorithm: GeneticAlgorithm):
        np.random.seed(algorithm.config.get('rand_seed'))
        mutation_prob = algorithm.config.get('mut_prob')
        dim = algorithm.config.get('dim')
        lower_bound, upper_bound = algorithm.config.get("solution_constraint")
        for x in algorithm.state_data["population"]:
            if np.random.uniform(0, 1) >= mutation_prob:
                continue
            
            mutated_gene_idx = np.random.randint(0, dim)
            new_gene = np.random.uniform(lower_bound, upper_bound)
            x[mutated_gene_idx] = new_gene