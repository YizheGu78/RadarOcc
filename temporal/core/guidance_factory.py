"""Route explicit distribution configs separately from legacy range guidance."""


def build_guidance(config):
    if not config or config.get('kind') != 'doppler_distribution':
        from .doppler_guidance import build_guidance as build_range_guidance
        return build_range_guidance(config)

    from .doppler_distribution import DopplerDistributionGuidance
    options = dict(config)
    options.pop('kind')
    if not options.pop('enabled', True):
        return None
    guidance = DopplerDistributionGuidance(**options)
    return guidance if guidance.ranking or guidance.attention else None
