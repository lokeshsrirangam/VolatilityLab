import { describe, expect, it } from 'vitest';
import { HERO_SLIDES, wrapCarouselIndex } from './carouselData';

describe('research theme carousel', () => {
  it('has five locally stored image slides with working research destinations', () => {
    expect(HERO_SLIDES).toHaveLength(5);
    expect(HERO_SLIDES.every(slide => slide.image.startsWith('/images/') && slide.page)).toBe(true);
  });

  it('moves forward and backward with wraparound', () => {
    expect(wrapCarouselIndex(0, -1)).toBe(4);
    expect(wrapCarouselIndex(4, 1)).toBe(0);
    expect(wrapCarouselIndex(2, 1)).toBe(3);
  });

  it('handles an empty slide list safely', () => {
    expect(wrapCarouselIndex(0, 1, 0)).toBe(0);
  });
});
