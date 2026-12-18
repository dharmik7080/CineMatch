from django.test import TestCase
from django.urls import reverse

class UniversalSearchTests(TestCase):
    def test_universal_search_empty_query(self):
        response = self.client.get(reverse('universal_search'))
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data['movies'], [])
        self.assertEqual(data['tv_shows'], [])
        self.assertEqual(data['people'], [])

    def test_universal_search_with_query(self):
        response = self.client.get(reverse('universal_search'), {'q': 'Inception'})
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIn('movies', data)
        self.assertIn('tv_shows', data)
        self.assertIn('people', data)


class SearchResultsPageTests(TestCase):
    def test_search_results_empty_query(self):
        response = self.client.get(reverse('search_results'))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "No results found")

    def test_search_results_with_query(self):
        response = self.client.get(reverse('search_results'), {'q': 'Inception'})
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Search Results")
        self.assertContains(response, "Inception")


from django.contrib.auth.models import User
from core.models import RecommendationFeedback
from unittest.mock import patch
import numpy as np

class ExploreViewsTests(TestCase):
    def setUp(self):
        self.user = User.objects.create_user(username='testuser', password='password')
        self.client.login(username='testuser', password='password')

    def test_explore_movies_page(self):
        response = self.client.get(reverse('explore_movies'))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Explore Movie Library")

    def test_explore_tv_page(self):
        response = self.client.get(reverse('explore_tv'))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Explore TV Series Library")


class RecommendationFeedbackTests(TestCase):
    def setUp(self):
        self.user = User.objects.create_user(username='recommendation-user', password='password')
        self.client.login(username='recommendation-user', password='password')

    def test_not_interested_hides_a_title_from_future_recommendations(self):
        response = self.client.post(
            reverse('mark_not_interested'),
            {'media_id': 157336, 'media_type': 'movie'},
        )
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()['success'])
        self.assertTrue(
            RecommendationFeedback.objects.filter(
                user=self.user, media_id=157336, media_type='movie'
            ).exists()
        )

    @patch('core.views.get_cached_poster', return_value='https://example.test/poster.jpg')
    @patch('core.views.TMDBClient')
    def test_recommender_excludes_not_interested_titles(self, mock_client, _mock_poster):
        from core import views

        MovieWatchlist = views.MovieWatchlist
        MovieWatchlist.objects.create(user=self.user, media_id=1, media_type='movie')
        RecommendationFeedback.objects.create(user=self.user, media_id=2, media_type='movie')
        mock_client.return_value.get_streaming_or_theatre_links.return_value = ''
        original_dict, original_similarity = views.MOVIE_DICT, views.MOVIE_SIMILARITY
        try:
            views.MOVIE_DICT = {
                'movie_id': {0: 1, 1: 2, 2: 3},
                'title': {0: 'Seed', 1: 'Hidden', 2: 'Visible'},
                'tags': {0: 'space', 1: 'space drama', 2: 'space adventure'},
            }
            views.MOVIE_SIMILARITY = np.array([
                [1.0, 0.95, 0.90],
                [0.95, 1.0, 0.60],
                [0.90, 0.60, 1.0],
            ])
            results = views.get_recommendations([1], 'movie', user=self.user)
        finally:
            views.MOVIE_DICT, views.MOVIE_SIMILARITY = original_dict, original_similarity

        self.assertEqual([item['movie_id'] for item in results], [3])
        self.assertEqual(results[0]['recommendation_reason'], 'Because you saved Seed')

    @patch('core.views.get_cached_poster', return_value='https://example.test/poster.jpg')
    @patch('core.views.TMDBClient')
    def test_recommender_limits_repeated_franchises(self, mock_client, _mock_poster):
        from core import views

        views.MovieWatchlist.objects.create(user=self.user, media_id=1, media_type='movie')
        mock_client.return_value.get_streaming_or_theatre_links.return_value = ''
        original_dict, original_similarity = views.MOVIE_DICT, views.MOVIE_SIMILARITY
        try:
            views.MOVIE_DICT = {
                'movie_id': {0: 1, 1: 2, 2: 3, 3: 4},
                'title': {
                    0: 'Seed Film', 1: 'Harry Potter and the Sorcerer Stone',
                    2: 'Harry Potter and the Chamber of Secrets', 3: 'Arrival',
                },
                'tags': {0: 'magic', 1: 'magic wizard', 2: 'magic wizard', 3: 'science fiction'},
            }
            views.MOVIE_SIMILARITY = np.array([
                [1.0, 0.98, 0.97, 0.60],
                [0.98, 1.0, 0.99, 0.20],
                [0.97, 0.99, 1.0, 0.20],
                [0.60, 0.20, 0.20, 1.0],
            ])
            results = views.get_recommendations([1], 'movie', user=self.user)
        finally:
            views.MOVIE_DICT, views.MOVIE_SIMILARITY = original_dict, original_similarity

        titles = [item['title'] for item in results]
        self.assertEqual(sum(title.startswith('Harry Potter') for title in titles), 1)
        self.assertIn('Arrival', titles)


class AnalyticsDashboardTests(TestCase):
    def setUp(self):
        self.user = User.objects.create_user(username='testuser2', password='password')
        self.client.login(username='testuser2', password='password')

    def test_analytics_dashboard_view_renders(self):
        response = self.client.get(reverse('analytics_dashboard'))
        self.assertEqual(response.status_code, 200)
        self.assertIn('heatmap_img', response.context)
        self.assertIn('plotly_div', response.context)
        self.assertIn('network_img', response.context)
        # Verify that the Seaborn heatmap and Plotly scatter are not empty
        self.assertTrue(len(response.context['heatmap_img']) > 0)
        self.assertTrue(len(response.context['plotly_div']) > 0)
        self.assertTrue(len(response.context['network_img']) > 0)


class NormalizerTests(TestCase):
    def test_normalize_name(self):
        from core.utils import normalize_name
        
        # Test standard known services
        self.assertEqual(normalize_name("hotstar"), "disney+")
        self.assertEqual(normalize_name("JioHotstar"), "disney+")
        self.assertEqual(normalize_name("jio hotstar"), "disney+")
        self.assertEqual(normalize_name("Disney+ Hotstar"), "disney+")
        self.assertEqual(normalize_name("Prime Video"), "prime video")
        self.assertEqual(normalize_name("netflix"), "netflix")
        
        # Test unknown/missing service (defaults to original name)
        self.assertEqual(normalize_name("SomeUnknownService"), "SomeUnknownService")
        self.assertEqual(normalize_name(""), "")


class GenreViewTests(TestCase):
    def setUp(self):
        self.user = User.objects.create_user(username='testuser_genre', password='password')
        self.client.login(username='testuser_genre', password='password')

    def test_movies_by_genre_view(self):
        response = self.client.get(reverse('movies_by_genre', kwargs={'genre_name': 'Sci-Fi'}))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Genre: Sci-Fi")

    def test_tv_shows_by_genre_view(self):
        # Should normalize Sci-Fi -> Sci-Fi & Fantasy for TV shows
        response = self.client.get(reverse('tv_shows_by_genre', kwargs={'genre_name': 'Sci-Fi'}))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Genre: Sci-Fi &amp; Fantasy")


class ContinueWatchingSyncTests(TestCase):
    def setUp(self):
        self.user = User.objects.create_user(username='syncuser', password='password')

    def test_sync_unauthenticated_user_rejected(self):
        response = self.client.post(reverse('sync_continue_watching'), data='[]', content_type='application/json')
        self.assertEqual(response.status_code, 401)

    def test_sync_creates_and_returns_items(self):
        self.client.login(username='syncuser', password='password')
        payload = [
            {
                'id': '299534',
                'type': 'movie',
                'title': 'Avengers: Endgame',
                'poster_url': 'https://example.com/endgame.jpg'
            },
            {
                'id': '95350',
                'type': 'tv',
                'title': 'Lanterns',
                'poster_url': 'https://example.com/lanterns.jpg',
                'season': '1',
                'episode': '2',
                'episode_title': 'Trust Fall'
            }
        ]
        import json
        response = self.client.post(
            reverse('sync_continue_watching'),
            data=json.dumps(payload),
            content_type='application/json'
        )
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertTrue(data['success'])
        self.assertEqual(len(data['continue_watching']), 2)
        
        # Verify db models exist
        from core.models import ContinueWatching
        self.assertEqual(ContinueWatching.objects.filter(user=self.user).count(), 2)
        
        tv_log = ContinueWatching.objects.get(user=self.user, media_type='tv')
        self.assertEqual(tv_log.title, 'Lanterns')
        self.assertEqual(tv_log.season, 1)
        self.assertEqual(tv_log.episode, 2)
        self.assertEqual(tv_log.episode_title, 'Trust Fall')


class ClearLogoAndUiPolishTests(TestCase):
    def setUp(self):
        self.user = User.objects.create_user(username='polish_user', password='password')
        self.client.login(username='polish_user', password='password')

    def test_extract_clear_logo_prefers_english_png(self):
        from core.utils import extract_clear_logo_url

        payload = {
            'images': {
                'logos': [
                    {'file_path': '/fr_logo.png', 'iso_639_1': 'fr', 'vote_average': 9.0, 'width': 800},
                    {'file_path': '/en_logo.svg', 'iso_639_1': 'en', 'vote_average': 9.0, 'width': 800},
                    {'file_path': '/en_logo.png', 'iso_639_1': 'en', 'vote_average': 5.0, 'width': 500},
                ]
            }
        }
        self.assertEqual(
            extract_clear_logo_url(payload),
            'https://image.tmdb.org/t/p/original/en_logo.png',
        )
        self.assertEqual(extract_clear_logo_url({}), '')

    def test_universal_search_includes_matching_watch_groups(self):
        from core.models import WatchGroup

        group = WatchGroup.objects.create(name='Sci-Fi Friday', creator=self.user)
        group.members.add(self.user)
        with patch('core.views.get_resilient_session') as mock_sess:
            mock_resp = mock_sess.return_value.get.return_value
            mock_resp.status_code = 200
            mock_resp.json.return_value = {'results': []}
            response = self.client.get(reverse('universal_search'), {'q': 'Sci-Fi'})

        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(len(data['groups']), 1)
        self.assertEqual(data['groups'][0]['name'], 'Sci-Fi Friday')

    def test_analytics_wrapped_context_and_streaks(self):
        from core.models import CachedMedia, MovieWatchlist

        CachedMedia.objects.create(
            media_id=27205,
            media_type='movie',
            data={
                'genres': [{'name': 'Sci-Fi'}],
                'release_date': '2010-07-16',
                'credits': {
                    'cast': [{'id': 6193, 'name': 'Leonardo DiCaprio', 'profile_path': '/leo.jpg'}],
                    'crew': [{'id': 525, 'name': 'Christopher Nolan', 'job': 'Director', 'profile_path': '/nolan.jpg'}],
                },
            },
        )
        MovieWatchlist.objects.create(user=self.user, media_id=27205, media_type='movie')
        response = self.client.get(reverse('analytics_dashboard'))
        self.assertEqual(response.status_code, 200)
        self.assertIn('wrapped', response.context)
        wrapped = response.context['wrapped']
        self.assertEqual(wrapped['top_genre'], 'Sci-Fi')
        self.assertEqual(wrapped['top_actors'][0]['name'], 'Leonardo DiCaprio')
        self.assertEqual(wrapped['top_directors'][0]['name'], 'Christopher Nolan')
        self.assertGreaterEqual(wrapped['longest_streak'], 1)
        self.assertContains(response, 'CINEMATCH WRAPPED')

    def test_cinebot_returns_saved_state_and_year(self):
        import json
        from core.models import MovieWatchlist

        MovieWatchlist.objects.create(user=self.user, media_id=27205, media_type='movie')
        with patch('core.views.get_resilient_session') as mock_sess:
            gemini_resp = type('Resp', (), {
                'status_code': 200,
                'json': lambda _self: {
                    'candidates': [{
                        'content': {
                            'parts': [{
                                'text': '{"reply": "Try Inception!", "recommendations": [{"title": "Inception", "media_type": "movie", "ai_reason": "Mind-bending."}]}'
                            }]
                        }
                    }]
                },
            })()
            tmdb_resp = type('Resp', (), {
                'status_code': 200,
                'json': lambda _self: {
                    'results': [{
                        'id': 27205,
                        'media_type': 'movie',
                        'vote_average': 8.4,
                        'release_date': '2010-07-16',
                        'poster_path': '/inc.jpg',
                    }]
                },
            })()
            mock_sess.return_value.post.return_value = gemini_resp
            mock_sess.return_value.get.return_value = tmdb_resp

            response = self.client.post(
                reverse('cinebot_chat_api'),
                data=json.dumps({'message': 'mind bending movie'}),
                content_type='application/json',
            )

        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertTrue(data['is_authenticated'])
        self.assertEqual(data['recommendations'][0]['release_year'], '2010')
        self.assertTrue(data['recommendations'][0]['is_saved'])

    @patch('core.views.get_resilient_session')
    def test_movie_and_tv_detail_render_clearlogo_and_ends_at(self, mock_sess):
        from core.models import CachedMedia

        CachedMedia.objects.create(
            media_id=27205,
            media_type='movie',
            data={
                'id': 27205,
                'imdb_id': 'tt1375666',
                'title': 'Inception',
                'overview': 'Dream heist.',
                'release_date': '2010-07-16',
                'runtime': 148,
                'vote_average': 8.4,
                'genres': [{'name': 'Action'}],
                'poster_path': '/poster.jpg',
                'backdrop_path': '/backdrop.jpg',
                'images': {
                    'logos': [{'file_path': '/inception_logo.png', 'iso_639_1': 'en', 'vote_average': 8.0, 'width': 600}],
                    'backdrops': [],
                },
                'credits': {'cast': [], 'crew': []},
                'videos': {'results': []},
                'watch/providers': {'results': {}},
                'similar': {'results': []},
                'reviews': {'results': []},
                'external_ids': {},
                'keywords': {'keywords': []},
            },
        )
        CachedMedia.objects.create(
            media_id=1396,
            media_type='tv',
            data={
                'id': 1396,
                'name': 'Breaking Bad',
                'overview': 'Chemistry teacher turns cook.',
                'first_air_date': '2008-01-20',
                'number_of_seasons': 5,
                'number_of_episodes': 62,
                'episode_run_time': [47],
                'vote_average': 8.9,
                'genres': [{'name': 'Drama'}],
                'poster_path': '/bb_poster.jpg',
                'backdrop_path': '/bb_backdrop.jpg',
                'images': {
                    'logos': [{'file_path': '/bb_logo.png', 'iso_639_1': 'en', 'vote_average': 9.0, 'width': 600}],
                    'backdrops': [],
                },
                'credits': {'cast': [], 'crew': []},
                'videos': {'results': []},
                'watch/providers': {'results': {}},
                'similar': {'results': []},
                'reviews': {'results': []},
                'external_ids': {'imdb_id': 'tt0903747'},
                'keywords': {'results': []},
                'seasons': [{'season_number': 1, 'name': 'Season 1', 'episode_count': 7}],
            },
        )

        mock_resp = mock_sess.return_value.get.return_value
        mock_resp.status_code = 200
        mock_resp.json.return_value = {}

        movie_res = self.client.get(reverse('movie_detail', kwargs={'movie_id': 27205}))
        self.assertEqual(movie_res.status_code, 200)
        self.assertContains(movie_res, 'https://image.tmdb.org/t/p/original/inception_logo.png')
        self.assertContains(movie_res, 'id="movie-ends-at"')
        self.assertContains(movie_res, 'initEndsAtClock')

        tv_res = self.client.get(reverse('tv_show_detail', kwargs={'series_id': 1396}))
        self.assertEqual(tv_res.status_code, 200)
        self.assertContains(tv_res, 'https://image.tmdb.org/t/p/original/bb_logo.png')
        self.assertContains(tv_res, 'id="tv-ends-at"')
        self.assertContains(tv_res, '47m/ep')
